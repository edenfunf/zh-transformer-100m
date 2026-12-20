// 三候选同时试一个位置，Lookup 则要验证连续三个位置。两条路径的角度和能看到的历史都不同。
// 每行 QKV 按 768 + 256 + 256 排，4 个 block 只旋转前 1,024 个数，V 直接复制。
extern "C" __global__ void rotate_store(
    const float* z, const float* cos, const float* sin, const long long* slots,
    float* q, float* kv) {
    int row = blockIdx.x;
    int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (slots[row] < 0 || slots[row] >= 323) return;
    int col = j % 64;
    const float* x = z + row * 1280;
    int offset = (j / 64 - 12) * 323 * 64 + int(slots[row]) * 64 + col;
    float other = col < 32 ? -x[j + 32] : x[j - 32];
    // 和 PyTorch 版 RoPE 一样，先分别舍入两个乘积再相加。合成 FMA 后末位可能不同。
#ifdef LOOKUP
    cos += row * 64;
    sin += row * 64;
#endif
    float v = __fadd_rn(__fmul_rn(x[j], cos[col]), __fmul_rn(other, sin[col]));
    if (j < 768) {
        q[row * 768 + j] = v;
    } else {
        kv[offset] = v;
        kv[4 * 323 * 64 + offset] = x[j + 256];
    }
}

__device__ float warp_sum(float x) {
    for (int i = 16; i; i >>= 1)
        x += __shfl_down_sync(0xffffffff, x, i);
    return x;
}

// 最多 320 个历史 token。加上三个候选要存 323 格，但每个候选只看前文和自己，一行最多 321 个分数。
extern "C" __global__ void attend(
    const float* q, const float* kv, const long long* slots, float* out,
    int head_stride, int row_stride) {
    int head = blockIdx.x, row = blockIdx.y;
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
#ifdef LOOKUP
    // 第三行可以看到前两行，但仍然不能超过 scores 的最后一格。
    if (slots[row] < 0 || slots[row] > 320) return;
    int past = int(slots[row]);
    int own = past;
#else
    if (slots[0] < 0 || slots[0] > 320) return;
    int past = int(slots[0]);
    int own = past + row;
#endif
    // 每三个 Q head 直接读同一组 K/V，省掉把 4 组展开成 12 组的拷贝。
    const float* key = kv + (head / 3) * 323 * 64;
    const float* value = key + 4 * 323 * 64;
    const float* query = q + head * head_stride + row * row_stride;
    __shared__ float scores[321], partial[8][64], work[8];

    float lo = query[lane], hi = query[lane + 32];
    float top = -3.402823466e38f;
    // 我试过连预留的空位一起算，12 个开头都变慢了。这里只遍历有效位置。
    for (int i = warp; i <= past; i += 8) {
        // 另外两个候选也占着缓存。最后一列要跳到当前候选自己的位置。
        int k = (i == past ? own : i) * 64 + lane;
        float s = warp_sum(lo * key[k] + hi * key[k + 32]) * 0.125f;
        if (lane == 0) {
            scores[i] = s;
            top = fmaxf(top, s);
        }
    }
    if (lane == 0) work[warp] = top;
    __syncthreads();
    float peak = work[0];
    for (int j = 1; j < 8; ++j) peak = fmaxf(peak, work[j]);
    // 下面要用 work 存分母的部分和，先等所有 warp 读完最大值。
    __syncthreads();

    float sum = 0.f;
    for (int i = t; i <= past; i += 256) {
        float p = expf(scores[i] - peak);
        scores[i] = p;
        sum += p;
    }
    sum = warp_sum(sum);
    if (lane == 0) work[warp] = sum;
    __syncthreads();
    float denom = 0.f;
    for (int j = 0; j < 8; ++j) denom += work[j];

    float a = 0.f, b = 0.f;
    for (int i = warp; i <= past; i += 8) {
        int k = (i == past ? own : i) * 64 + lane;
        a += scores[i] * value[k];
        b += scores[i] * value[k + 32];
    }
    partial[warp][lane] = a;
    partial[warp][lane + 32] = b;
    __syncthreads();
    if (t < 64) {
        float y = 0.f;
        for (int j = 0; j < 8; ++j) y += partial[j][t];
        out[(row * 12 + head) * 64 + t] = y / denom;
    }
}
