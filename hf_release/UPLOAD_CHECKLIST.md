# Hugging Face 发布检查清单（2026-12-20，开源版）

状态：**Apache-2.0 已选定并添加 LICENSE；GitHub repo 已转 public；HF 账号尚未注册/上传**。

## 已完成

- [x] **LICENSE = Apache-2.0**：根目录 `LICENSE`、`hf_release/LICENSE`，模型卡 YAML `license: apache-2.0`。
- [x] GitHub `https://github.com/WmjXiaoJun/VWModel` 转为 public。
- [x] 发布包 `hf_release/`：主模型 `entia_3s2.pt` + 单模型 `entia_3s2_classjoint.pt`、
  `config.json`、`eval_results.json`、`code/vwmodel` 快照、`inference_example.py`、`requirements.txt`、
  `docs/`、`demo/`、`MANIFEST.json`。
- [x] 发布包 standalone 推理已测：`pos shape (1, 30, 5, 3)`（bundled code + weight）。
- [x] checkpoints sha256：main `9abc42ec…b9683b`、classjoint `664f64a0…3083f`。
- [x] secret scan：tracked 文件中未发现 HF/GitHub/API key 或私钥模式；`data/` 未提交，`_scratch/` 被忽略。
- [x] GitHub Release **v0.1.0**（prerelease）已发布，附 `entia_3s2.pt` + `entia_3s2_classjoint.pt`：
  https://github.com/WmjXiaoJun/VWModel/releases/tag/v0.1.0

## 还需要你本人做（我无法代做）

1. **用 GitHub 登录注册 HF 账号**：打开 https://huggingface.co/join ，
   点 **Sign up with GitHub** → 授权 GitHub（OAuth）→ 填 HF username（可用 `WmjXiaoJun`，若占用可加后缀）与邮箱接受条款。
   这一步需要你的 GitHub 登录/2FA + 邮箱验证；我无法代替你输入凭证/验证码。
2. **创建访问 token**：HF → Settings → Access Tokens → New token（**Write**）。本机设置：
   ```powershell
   $env:HF_TOKEN="hf_..."   # 只在本地设，不要贴聊天/git
   ```
3. **上传**：
   ```powershell
   $env:PYTHONPATH=$PWD.Path
   .\.venv\Scripts\python.exe tools\publish_to_hf.py --repo-id <你的HF账号>/entia-3s2 --private
   # 检查 https://huggingface.co/<账号>/entia-3s2 后，再去掉 --private 公开（或直接 API 改 public）
   ```
   或者手动 `huggingface_hub.upload_folder`。

## 上传前最后一眼

- [ ] HF repo id 用 `<账号>/entia-3s2` 或 `<账号>/ENTIA-3s2`（不要与 GitHub 自动混）。
- [ ] `hf_release/README.md` 状态已改 research preview（已是）。
- [ ] README 的模型卡已写明：state-only、非通用物理引擎、无像素/3DGS、无 JEPA 对比、9.881 是 frozen72。
- [ ] 公开 HF repo optional: HF **Space** 单独建一个，把 `hf_release/demo/` 当静态页面（model repo 不渲染 HTML）。
- [ ] 可选：把 GitHub repo 的 `LICENSE` 也同步在 GitHub About 里设置 Apache-2.0。
