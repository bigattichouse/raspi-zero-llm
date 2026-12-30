| Configuration | KL mean / p99 (or fp32 mass kept) | top-1 | answers identical | ARC-Easy | HellaSwag |
| --- | --- | --- | --- | --- | --- |
| exact | 6.95e-03 / 5.95e-02 | 96.0 % | 40 / 40 | 53.8 % (reference) | 37.4 % (reference) |
| cull0.6 | mass 99.98 % (min 98.3 %) | 96.0 % | 40 / 40 | 54.0 % (+0.2, CI -0.4 to +0.8) | 37.0 % (-0.4, CI -1.2 to +0.4) |
| cull0.5 | mass 99.95 % (min 97.5 %) | 96.0 % | 38 / 40 | 53.0 % (-0.8, CI -2.0 to +0.2) | 36.8 % (-0.6, CI -1.8 to +0.6) |
| cull0.4 | mass 99.42 % (min 0.0 %) | 95.5 % | 36 / 40 | 52.4 % (-1.4, CI -2.8 to -0.2) | 36.2 % (-1.2, CI -3.0 to +0.6) |
| cull0.3 | mass 99.18 % (min 0.0 %) | 95.5 % | 31 / 40 | 51.6 % (-2.2, CI -4.0 to -0.4) | 34.0 % (-3.4, CI -6.2 to -0.6) |
