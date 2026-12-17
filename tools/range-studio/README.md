# Range Studio | 翻前范围编辑原型

Range Studio builds weighted **preflop input ranges** for Riverline postflop analysis. It does not solve preflop or claim that the built-in frequencies are GTO. Open [Range-Studio.html](Range-Studio.html) in a browser from a local checkout; no server, network, account, or dependencies are needed.

## 编辑可复用的预设 · Editing reusable presets

1. 在「进攻范围」选择线性或极化，并设置覆盖率；点任一牌型编辑 0–100% 频率。
2. 「保存当前锚点」以实际覆盖率登记该快照；未保存时不自动重新分配其他牌的权重。相邻锚点之间逐手插值。可继续编辑其他锚点。
3. 「保存自定义预设 JSON」导出两套锚点；在新会话「导入预设 JSON」恢复。输入严格验证 169 牌型、0–1 权重与锚点次序，导入失败不改变当前设置。顶栏「导出 JSON」用于导出**当前范围**，不是可导入的锚点文件。
4. 「受限防守」用同一示例顺序把到达范围按加权组合排序；前 25% − 前 8% 选中其 8–25% 区间，边界牌可部分入选。按默认策略保留另一动作，发生冲突时只取可用份额；选择「允许重分配冲突」才会从另一动作转移缺口。显示到达口径与全牌口径，支持撤销。逐手调整和高级的整体缩放仍可用。范围裁剪只从原范围扣除份额。所有默认值均为合成示例。

Range coverage is weighted combinations divided by 1,326, not the count of colored matrix cells. Tight presets may intentionally come in below the target rather than add unwanted hands. Combine defense outputs only with a range from the matching preflop line; the tool does not infer that line for you.

## Riverline CPU reference handoff

In the **Riverline** tab assign each side's OOP/IP snapshot explicitly, then enter the five-card board, pot and effective stack. Each matrix class expands into its actual suit combinations with the same frequency per combination; blocked cards and zero-weight combos are omitted. No rescaling. The downloaded `riverline-river-input.txt` is the `riverline-river-review/1` stdin frame used by the existing CPU CLI, with a fixed example tree (OOP 33%, IP 50%, no raises), 500-round ceiling, and a 1 cbb half-NashConv goal. The solver may refuse an over-budget input or fail to reach the target; the editor does not bypass its guards. This is not GPU or desktop-product integration.

Example on Windows, from repository root:

```powershell
$env:RIVERLINE_INDEPENDENT_SOURCE_COMMIT = (git rev-parse HEAD).Trim()
cargo build --manifest-path src/cpu/Cargo.toml --bin riverline-independent
python -c "import pathlib,subprocess; p=pathlib.Path; subprocess.run([str(p('src/cpu/target/debug/riverline-independent.exe').resolve()),'--memory-limit','134217728','river-wide-review-stdin'],input=p('riverline-river-input.txt').read_bytes(),check=True)"
```

Place the downloaded file in the current folder for this command. Pass it as bytes: converting line endings or inserting a BOM will invalidate the existing protocol.

```powershell
node tools/range-studio/check.mjs
node tools/range-studio/check.mjs src/cpu/target/debug/riverline-independent.exe
```

The second check additionally runs a small, synthetic river solve. No private ranges, GPU run, or performance claim is included.
