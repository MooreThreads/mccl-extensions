<!--
This file has been modified by Moore Threads Technology Co., Ltd.
Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.
-->

# Contributing to MCCL Extensions

Fork [https://github.com/MooreThreads/mccl-extensions](https://github.com/MooreThreads/mccl-extensions)
and submit changes through its pull requests. Use the
[issue tracker](https://github.com/MooreThreads/mccl-extensions/issues) for bug
reports and feature proposals.

Include the MUSA/MCCL versions, GPU architecture, build command and a minimal
reproducer. Discuss major API or algorithm changes first.

Keep EP and M2N independently buildable. Preserve public ABI, original copyright
and third-party notices. Include relevant tests and describe exactly which
hardware and node counts were validated. Do not submit credentials, private
addresses, internal logs or deployment-specific configuration.

Run CPU Python tests with:

```bash
python3 -m unittest discover -s mccl_ep/tests -p 'test_*.py' -v
python3 -m unittest discover -s mccl_m2n/tests -p 'test_*.py' -v
python3 -m unittest discover -s python/tests -p 'test_*.py' -v
```

GPU validation requires an appropriate MUSA environment; report unavailable
coverage explicitly. Contributions are submitted under the repository license.
Company contributor-agreement and security-reporting details must be finalized
by the project maintainers before enabling public contribution workflows.

### License
By submitting a contribution, you agree that it will be licensed under the
Apache License, Version 2.0 (Apache-2.0). We only accept contributions under
this license.
