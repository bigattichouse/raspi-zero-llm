| Configuration | KL mean / p99 (or fp32 mass kept) | top-1 | answers identical | ARC-Easy | HellaSwag |
| --- | --- | --- | --- | --- | --- |
| exact | 8.09e-03 / 7.27e-02 | 95.5 % | 40 / 40 | 53.4 % (reference) | 37.8 % (reference) |
| cull0.6 | mass 99.98 % (min 98.3 %) | 95.5 % | 39 / 40 | 53.6 % (+0.2, CI -0.6 to +1.0) | 37.2 % (-0.6, CI -1.4 to +0.0) |
| cull0.5 | mass 99.95 % (min 97.5 %) | 95.5 % | 39 / 40 | 52.6 % (-0.8, CI -2.0 to +0.4) | 37.2 % (-0.6, CI -1.8 to +0.4) |
| cull0.4 | mass 99.42 % (min 0.0 %) | 95.1 % | 37 / 40 | 52.0 % (-1.4, CI -3.0 to +0.0) | 36.2 % (-1.6, CI -3.4 to +0.2) |
| cull0.3 | mass 99.18 % (min 0.0 %) | 95.1 % | 31 / 40 | 51.4 % (-2.0, CI -4.0 to +0.0) | 34.0 % (-3.8, CI -6.6 to -1.0) |
