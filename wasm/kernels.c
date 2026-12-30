/* RID-GPT WebAssembly numerical kernels.
 * All model arithmetic is performed in WebAssembly; JavaScript only marshals
 * buffers and orchestrates the layer graph.
 */
typedef unsigned int u32;
extern double sqrt(double);
extern double exp(double);

__attribute__((export_name("linear")))
void linear(const double *x, const double *w, const double *b, double *y,
            u32 sequence, u32 in_features, u32 out_features) {
  for (u32 p=0; p<sequence; ++p) {
    for (u32 o=0; o<out_features; ++o) {
      double sum=b[o];
      const double *xr=x+p*in_features;
      const double *wr=w+o*in_features;
      for (u32 i=0; i<in_features; ++i) sum += xr[i]*wr[i];
      y[p*out_features+o]=sum;
    }
  }
}

__attribute__((export_name("layer_norm")))
void layer_norm(const double *x, const double *weight, const double *bias,
                double *y, u32 sequence, u32 width) {
  for (u32 p=0; p<sequence; ++p) {
    const double *row=x+p*width;
    double mean=0.0;
    for (u32 i=0; i<width; ++i) mean+=row[i];
    mean/=(double)width;
    double variance=0.0;
    for (u32 i=0; i<width; ++i) {
      double centered=row[i]-mean;
      variance+=centered*centered;
    }
    variance/=(double)width;
    double scale=1.0/sqrt(variance+1e-5);
    for (u32 i=0; i<width; ++i)
      y[p*width+i]=(row[i]-mean)*scale*weight[i]+bias[i];
  }
}

__attribute__((export_name("causal_attention")))
void causal_attention(const double *q, const double *k, const double *v,
                      double *out, u32 sequence, u32 heads, u32 head_width) {
  u32 width=heads*head_width;
  for (u32 h=0; h<heads; ++h) {
    for (u32 qp=0; qp<sequence; ++qp) {
      double maximum=-1.0e300;
      for (u32 kp=0; kp<=qp; ++kp) {
        double score=0.0;
        for (u32 f=0; f<head_width; ++f) {
          u32 c=h*head_width+f;
          score+=q[qp*width+c]*k[kp*width+c];
        }
        score/=sqrt((double)head_width);
        if (score>maximum) maximum=score;
      }
      double denominator=0.0;
      for (u32 kp=0; kp<=qp; ++kp) {
        double score=0.0;
        for (u32 f=0; f<head_width; ++f) {
          u32 c=h*head_width+f;
          score+=q[qp*width+c]*k[kp*width+c];
        }
        denominator+=exp(score/sqrt((double)head_width)-maximum);
      }
      for (u32 f=0; f<head_width; ++f) {
        double sum=0.0;
        for (u32 kp=0; kp<=qp; ++kp) {
          double score=0.0;
          for (u32 j=0; j<head_width; ++j) {
            u32 c=h*head_width+j;
            score+=q[qp*width+c]*k[kp*width+c];
          }
          double probability=exp(score/sqrt((double)head_width)-maximum)/denominator;
          sum+=probability*v[kp*width+h*head_width+f];
        }
        out[qp*width+h*head_width+f]=sum;
      }
    }
  }
}
