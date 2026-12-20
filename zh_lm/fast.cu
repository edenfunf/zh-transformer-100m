// 一次算一行或三行投影。是否能看见其他行，由 Attention 决定。
// 同一行权重只读一次，三行输入各自累加。这里只用 FP32。
__device__ __forceinline__ float reduce_sum(float a) {
    #pragma unroll
    for (int i=16; i; i>>=1) a+=__shfl_down_sync(0xffffffff,a,i);
    return a;
}

template<int D, int N, int W>
__device__ __forceinline__ void dot_rows(const float4* __restrict__ x,
        const float4* __restrict__ mat, float* __restrict__ y, int m) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int row=blockIdx.x*(blockDim.x/(32*W))+warp/W;
    int w=warp%W;
    float acc[N]={};
    #pragma unroll
    for (int j=0; j<D/4; j+=32*W) {
        int k=j+w*32+lane;
        if (k<D/4) {
            float4 v=mat[row*(D/4)+k];
            #pragma unroll
            for (int i=0; i<N; ++i) {
                float4 u=x[i*(D/4)+k];
                acc[i]+=v.x*u.x;
                acc[i]+=v.y*u.y;
                acc[i]+=v.z*u.z;
                acc[i]+=v.w*u.w;
            }
        }
    }
    __shared__ float tmp[N][32];
    #pragma unroll
    for (int i=0;i<N;i++) {
        acc[i]=reduce_sum(acc[i]);
        if (W>1 && lane==0) tmp[i][warp]=acc[i];
    }
    if constexpr(W>1) __syncthreads();
    if (w==0 && lane==0) {
        #pragma unroll
        for (int i=0;i<N;i++) {
            #pragma unroll
            for(int l=1;l<W;++l) acc[i]+=tmp[i][warp+l];
            y[i*m+row]=acc[i];
        }
    }
}
#define MV(D,N,W) extern "C" __global__ void mv_##D##_##N##_##W(const float4* x,const float4* a,float* y,int m){dot_rows<D,N,W>(x,a,y,m);}
#define VERSIONS(D,N) MV(D,N,1) MV(D,N,2) MV(D,N,4)
VERSIONS(768,1)
VERSIONS(2048,1)
VERSIONS(768,3)
VERSIONS(2048,3)

// 把残差相加和下一次 RMSNorm 合并。残差本身也要留下，后面的加法还会用到。
extern "C" __global__ void residual(float* __restrict__ h, const float* __restrict__ add,
                                    const float* __restrict__ gamma,float* __restrict__ out) {
    int t=threadIdx.x, base=blockIdx.x*768+t;
    __shared__ float partial[8], inv;
    float v[3],sq=0.f;
    #pragma unroll
    for(int k=0;k<3;k++){
        int i=base+256*k;
        v[k]=h[i]+add[i];
        h[i]=v[k];
        sq+=v[k]*v[k];
    }
    sq=reduce_sum(sq);
    if ((t&31)==0) partial[t/32]=sq;
    __syncthreads();
    if(t<32) {
        float z=reduce_sum(t<8?partial[t]:0.f);
        if(t==0) inv=rsqrtf(z/768.f+1.e-6f);
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<3;k++) out[base+256*k]=v[k]*inv*gamma[t+256*k];
}

extern "C" __global__ void activation(const float* z,float* y) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int i=(j/2048)*4096+(j%2048);
    float v=z[i];
    y[j]=v/(1.f+expf(-v))*z[i+2048];
}

// softmax 后均非负，按浮点位模式比较，低 32 位用反向 ID 处理同分。
// 输入有相同概率时，PyTorch 的 topk 并不保证同样的先后次序。
using U64=unsigned long long;
__device__ __forceinline__ U64 warp_max(U64 x){
    #pragma unroll
    for(int j=16;j;j>>=1){
        U64 v=__shfl_xor_sync(0xffffffff,x,j);
        x=x>v?x:v;
    }
    return x;
}
template<int W>
__device__ __forceinline__ U64 max_all(U64 x){
    __shared__ U64 parts[W];
    int t=threadIdx.x;
    U64 a=warp_max(x);
    if((t&31)==0)parts[t/32]=a;
    __syncthreads();
    U64 b=(t&31)<W?parts[t&31]:0;
    __syncthreads();
    return warp_max(b);
}
extern "C" __global__ void tiles(const float* p,U64* dst) {
    int i=blockIdx.x*256+threadIdx.x;
    U64 v=(U64(__float_as_uint(p[i]))<<32) | unsigned(~i);
    #pragma unroll
    for(int k=0;k<4;k++){
        U64 b=max_all<8>(v);
        if(threadIdx.x==0)dst[blockIdx.x*4+k]=b;
        if(v==b)v=0;
    }
}
extern "C" __global__ void best3(const U64* tiles_in,long long* ids,float* probs,bool* tied) {
    int t=threadIdx.x;
    U64 v=t<500?tiles_in[t]:0;
    unsigned last=0;
    bool same=false;
    #pragma unroll
    for(int k=0;k<4;k++){
        U64 b=max_all<16>(v);
        if(t==0){
            unsigned bits=unsigned(b>>32);
            if(k && bits==last)same=true;
            if(k<3){
                ids[k]=~unsigned(b);
                probs[k]=__uint_as_float(bits);
            }
            last=bits;
        }
        if(v==b)v=0;
    }
    if(t==0)*tied=same;
}

// 预填时 K/V 一边存 4 组到永久缓存，一边给 SDPA 写好 12 组临时输入。
extern "C" __global__ void pre_rope(const float* z,const float* c,const float* s,
                                    float* q,float* k,float* v,float* kv,int n){
    int row=blockIdx.x,j=threadIdx.x+blockIdx.y*256,col=j%64;
    const float* x=z+row*1280;
    float other=col<32?-x[j+32]:x[j-32];
    float val=__fadd_rn(__fmul_rn(x[j],c[row*64+col]),__fmul_rn(other,s[row*64+col]));
    if (j<768) q[row*768+j]=val;
    else {
        int head=(j-768)/64;
        int dst=(head*323+row)*64+col;
        float raw=x[j+256];
        kv[dst]=val;
        kv[dst+4*323*64]=raw;
        #pragma unroll
        for(int t=0;t<3;t++){
            int a=((head*3+t)*n+row)*64+col;
            k[a]=val;
            v[a]=raw;
        }
    }
}
