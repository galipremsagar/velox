# Optional GPU environment defaults

The experimental configuration key `cudf.wxd_gpu_defaults_enabled` is off by default.
When enabled, it applies environment settings from [WxdGpuDefaults.h](WxdGpuDefaults.h)
during GPU registration before UCXX and KvikIO initialize. UCX settings require
`cudf.exchange=true`. The remote I/O settings apply to KvikIO when
`cudf.hive.use-buffered-input=false`. Existing environment values take precedence.

The p180 benchmark supplies its own worker environment. See the
[release settings](https://github.com/galipremsagar/presto/tree/kratos_20261215/presto-native-execution/kratos-p180).
