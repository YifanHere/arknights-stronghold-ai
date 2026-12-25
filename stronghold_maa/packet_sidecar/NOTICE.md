# Node.js 抓包组件来源与重建

本目录保留 GPL-3.0-or-later 许可，全文见 [LICENSE](LICENSE)。

- 上游为 [c-x-b / arknights-live v0.2.8](https://github.com/c-x-b/arknights-live/tree/63375f884d2e2caddcffd923b1934e25c8174cbe)。`dist/sidecar.cjs` 由本项目的 TypeScript 和上游模块一起编译。`bin/ak-cap.exe` 从上游的 `native/ak-cap` 源码原样编译。
- YifanHere 在 PR #16 的提交 `4c8448f7586bb2323b604552ab464cececb79f8c` 中贡献集成代码。项目随后调整了导入路径、消息时效检查、结算清理、连续对局处理、Npcap 权限判断和临时文件清理。2026-12-25 加入离线自检、内置运行时优先选择和发行包构建流程。
- 发行包中的 Node.js v24.24.0 来自 [Node.js 官方 Windows x64 发行版](https://nodejs.org/dist/v24.24.0/)。完整版权和依赖许可见发行包根目录下的 `runtime/node/LICENSE`。
- 发行包仅使用本项目已有的当前版本映射表和 AlphaArk 模型中的效果数据。游戏静态数据归相应权利人所有，不在软件许可范围内。未附加参考仓的美术素材、游戏数据目录、对局记录或驱动。

## 从发行包重建

将同目录下的 `sidecar-source.zip` 解压到新目录。压缩包包含本项目辅助程序的源码、依赖锁定文件、构建脚本以及所用的上游引擎、采集器源码和许可。准备 Node.js 20+、npm 和 MinGW-w64 后，在解压目录中打开 PowerShell。

```powershell
$env:STRONGHOLD_REF_ROOT = (Resolve-Path 'arknights-live').Path
node arknights-live/scripts/build-capturer.js --force
Set-Location packet_sidecar
npm.cmd ci --ignore-scripts
npm.cmd run build
```

生成的 `arknights-live/bin/ak-cap.exe` 和 `packet_sidecar/dist/sidecar.cjs` 分别对应发行包本目录下的 `bin` 和 `dist`。还原后清除临时的 STRONGHOLD_REF_ROOT，使用发行包自带的 `data`。如需完整发行构建，请参阅同版本项目源码中的 `stronghold_maa/README.md` 与 `stronghold_maa/scripts/release_node.py`。
