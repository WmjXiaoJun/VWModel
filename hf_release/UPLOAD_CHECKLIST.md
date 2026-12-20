# Hugging Face 发布前检查清单（2026-12-20）

当前状态：**release candidate，尚未上传**。发布包已生成在 `hf_release/`，可直接作为 HF model repo 的目录。

## 必须由作者确认

- [ ] **LICENSE**（当前仓库与发布包都没有正式 licence；不要带 "license: other" 占位直接公开）。
  可选方案（只是建议，不是法律意见）：
  - 代码 Apache-2.0 + 权重 CC-BY-NC-4.0（研究/非商用），适合 research preview；
  - 全部 Apache-2.0 / MIT（更开放，需确认没有第三方限制）；
  - 其他自定义许可。
  决定后：写 `LICENSE`，把 `hf_release/README.md` YAML 的 `license:` 改成对应值。
- [ ] **代码公开方式**：GitHub `WmjXiaoJun/VWModel` 目前 private。发布包里已包含 `code/vwmodel` 源码快照与
  `pyproject.toml`；但模型卡片里如果要放 GitHub 链接，需要把 repo 改 public，或在 HF 上只依赖 `code/` 快照。
- [ ] **发布者/HF 账号**：本机没有 `HF_TOKEN`（`huggingface_hub.get_token()` 为空），我无法代上传。
  作者本地 `$env:HF_TOKEN = "hf_..."` 后可用下面命令。
- [ ] **HF repo id**：建议 `<你的账号>/entia-3s2`（例如 `wmjx / entia-3s2`），可先创建 private repo，自检后再公开。

## 上传命令

```powershell
$env:PYTHONPATH=$PWD.Path
$env:HF_TOKEN="hf_..."   # 仅本机设置，不要贴到聊天/git
.\.venv\Scripts\python.exe tools\publish_to_hf.py --repo-id <user>/entia-3s2 --private
# 自检后：
.\.venv\Scripts\python.exe tools\publish_to_hf.py --repo-id <user>/entia-3s2
```

或直接：

```python
from huggingface_hub import HfApi
api = HfApi()  # reads HF_TOKEN
api.create_repo("<user>/entia-3s2", repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path="hf_release", repo_id="<user>/entia-3s2", repo_type="model")
```

## 上传前最后自检

- [ ] `hf_release/entia_3s2.pt` sha256 = `9abc42ec6523021ed1f945133a222dc09efb33a93de439f11ba5fd9795b9683b`
- [ ] `hf_release/entia_3s2_classjoint.pt` sha256 = `664f64a04a59c3f9cf06b48c7f48b6f7d4d73926e8eb883e08e245d131e3083f`
- [ ] 运行 `python hf_release/inference_example.py`（先 `pip install -r hf_release/requirements.txt`）成功
- [ ] 模型卡声明：state-only、非通用物理引擎、无像素/3DGS、无 JEPA 对比、9.881 是 frozen72；
- [ ] 把 README 的 “Status: release candidate — license … must be confirmed” 改为 “Research preview”；
- [ ] 确认没有包含私有凭据、训练数据路径、其他人的数据；`data/` 未包含在 release 内；
- [ ] 如要放 dashboard：`hf_release/demo/index.html` 已在，可另建 HF Space 指向它（Model repo 不自动渲染 HTML）。
