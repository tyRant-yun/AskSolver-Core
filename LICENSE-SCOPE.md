# Licensing scope / 许可范围

The repository owner's first-party CPU/CUDA solver, Study reader and writer, tools, tests, build sources, original benchmark code and engineering documentation are licensed under the GNU Affero General Public License, version 3 or (at your option) any later version (SPDX: AGPL-3.0-or-later). See [LICENSE](LICENSE). This grant covers the owner's corresponding first-party source at immutable revisions distributed with AskSolver.

The independent Core implementation is not the legacy AGPL Postflop Solver adapter distributed by AskSolver. The [external implementation study](docs/research/source-provenance.md) records source observations, not a license grant or copied dependency. Preserve any existing third-party notices. The [CUDA source ledger](cuda/worker/SOURCES.md) documents the origin of first-party PTX/CUDA sources and separately licensed dependencies. NVIDIA driver APIs, driver, NVRTC, CUPTI, toolkit and their libraries/headers retain vendor terms; no NVIDIA component is relicensed by this repository. NumPy and other external dependencies likewise retain their own terms.

Imported third-party works, externally sourced or user-specific ranges and strategy archives, third-party data, logos, screenshots, recordings and other media remain outside this owner grant. Where no license is documented, no additional permission is granted. Historical source locks and provenance are retained unchanged. Ownership of first-party code does not establish rights in externally sourced data or materials. See [engineering/build instructions](CONTRIBUTING.md).

中文：自研 CPU、CUDA 内核、Study 存档与读取器、构建/测试/原创研究代码及原创工程文档采用 AGPL-3.0-or-later。外部依赖、数据、解档、品牌素材及授权未知材料仍独立处理；CUDA 驱动与工具链不属于本仓库重新授权范围，保留来源记录。
