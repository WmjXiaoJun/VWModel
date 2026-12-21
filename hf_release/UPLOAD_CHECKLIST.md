# Hugging Face 发布记录（2026-12-21，已公开）

- **HF model repo**：https://huggingface.co/xiaojun666/entia-3s2
- **v0.2 (2026-12-21 22:42)**：已上传 `entia_3s2_soup.pt`（sha256 `28ce0440…7b161`）与更新后的
  model card/config/eval/docs；HF repo 93 files，HF commit `b179998ad95e`。新的 best_v13 = soup_s4。
- **GitHub Release v0.2.0**：https://github.com/WmjXiaoJun/VWModel/releases/tag/v0.2.0
- **GitHub repo**：https://github.com/WmjXiaoJun/VWModel （public，Apache-2.0）
- **GitHub Release v0.1.0**：https://github.com/WmjXiaoJun/VWModel/releases/tag/v0.1.0
- HF repo visibility：public；HF API 验证 `private=False`、`license=apache-2.0`
- HF commit：`15298a13d716…`；90 个文件（89 个发布文件 + `.gitattributes`）
- 远端权重 LFS sha256 与本地一致：
  - `entia_3s2.pt` = `9abc42ec6523021ed1f945133a222dc09efb33a93de439f11ba5fd9795b9683b`
  - `entia_3s2_classjoint.pt` = `664f64a04a59c3f9cf06b48c7f48b6f7d4d73926e8eb883e08e245d131e3083f`

## 包含内容

`README.md`（model card）、`LICENSE`（Apache-2.0）、`config.json`、`eval_results.json`、
`entia_3s2.pt`、`entia_3s2_classjoint.pt`、`inference_example.py`、`requirements.txt`、
`code/vwmodel` 源码快照、`docs/`（verification/heldout/JEPA/YOLO/3DGS 等）、`demo/`（静态 dashboard）、
`runs/`（dashboard 的文档相对路径）、`MANIFEST.json`。

## 上传方式（复现）

```powershell
$env:HF_TOKEN="hf_..."            # 仅本地；不要提交/贴聊天
$env:HF_HUB_DISABLE_XET="1"       # 本机 Xet 被代理拦截；禁用 Xet 走普通 HTTP
.\.venv\Scripts\python.exe tools\publish_to_hf.py --repo-id xiaojun666/entia-3s2 --private
# 检查后公开：
.\.venv\Scripts\python.exe -c "from huggingface_hub import HfApi; HfApi().update_repo_settings('xiaojun666/entia-3s2', private=False, repo_type='model')"
```

已验证：匿名访问 https://huggingface.co/xiaojun666/entia-3s2 返回 200；
公开 API `https://huggingface.co/api/models/xiaojun666/entia-3s2` 返回 id/private=false/license=apache-2.0。
