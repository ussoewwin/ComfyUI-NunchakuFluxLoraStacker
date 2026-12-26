# バックアップ復元手順

## 変更内容
- Qwen3-VL-8B対応のため、vocab_sizeの自動検出機能を追加
- RuntimeError（vocab_size不一致）の処理を追加

## バックアップファイル
- `wrappers.py.backup` - 変更前のバックアップ

## 復元方法
バックアップから元に戻す場合、以下のコマンドを実行:

```bash
cd "D:\USERFILES\ComfyUI\ComfyUI\custom_nodes\comfyui-multigpu"
copy wrappers.py.backup wrappers.py
```

または、手動で `wrappers.py.backup` の内容を `wrappers.py` にコピーしてください。

## 変更箇所
1. 行652: `vocab_size_detected = None` を追加
2. 行690-696: vocab_sizeの検出処理を追加
3. 行704-712: vocab_sizeをmodel_optionsに追加する処理
4. 行717: `except ValueError as e:` を `except (ValueError, RuntimeError) as e:` に変更
5. 行724-746: vocab_size不一致エラーの処理を追加

