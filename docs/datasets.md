# Datasets for LogIQ

LogIQ works **100% offline** using the bundled synthetic sample logs and built-in generator. No external downloads are required.

## Bundled Sample Logs (Ready Out-of-the-Box)

- `data/samples/synthetic_mixed.log` — 2,400 lines (pipe format) covering 3 hours with 4 injected failure episodes: memory leak, authentication burst, disk I/O failure, and service crash.
- `data/samples/bgl_sample.log` — 1,200 lines (Loghub BGL format) with normal nodes and 3 alert episodes (`KERNDTLB`, `APPREAD`, `KERNSTOR`).

## Optional External Benchmarks (Loghub)

If you want to evaluate LogIQ on larger real-world logs, download free datasets from **[Loghub](https://github.com/logpai/loghub)** (mirrored on Zenodo and Kaggle):

- **BGL** (Blue Gene/L supercomputer logs)
- **OpenStack** (cloud infrastructure logs)
- **Linux** (operating system syslog logs)
- **HDFS v1** (distributed filesystem logs)

Store downloaded `.log` or `.txt` files locally inside `data/raw/` (gitignored) and load them via the dashboard's **Upload .log / .txt File** option.

