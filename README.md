# 睡蓮 / Suiren 3D

銀髪の男装王子「睡蓮」の3Dモデルと、ブラウザで動くビューアーです。形は設定画から測った寸法をもとに Python で作り、軍服の模様・髪の線・目には設定画の画素を使っています。軍服のほかに、私服を6着（色違いで20通り）着せ替えられます。

- [3Dモデルを見る](https://garashia.github.io/suiren-character-3d/)
- [制作記録（設定画との比較）](https://garashia.github.io/suiren-character-3d/making/)
- [設定画 13枚](https://garashia.github.io/suiren-character-3d/references/silver-prince/)

## 中身

| 場所 | 内容 |
| --- | --- |
| `model/Suiren.blend` | Blender 用のモデル（絵を埋め込み済み） |
| `docs/download/Suiren.glb` | 配布用モデル。骨 87 本、表情 26 種類、輪郭の補正 4 種類。ポーズと揺れの動きは含まない |
| `docs/` | 公開ページ。`web/build.mjs` が組み立てる |
| `src/build.py`, `src/suiren/` | モデルを作る Python |
| `src/fits.py`, `src/suiren/outfits.py`, `src/suiren/tailor.py` | 私服を作る Python。1着ずつ別のファイルになり、ページでは選んだ時に読み込む |
| `web/src/` | ビューアー、アニメ調の塗り、骨の動き |
| `tools/` | 拡大、確認画像、輪郭の比較、公開ページの動作確認 |
| `archive/prototype/` | 最初の試作（藍色の長髪の版） |

## 作り方の要点

- 頭の土台は[あかね 3D](https://github.com/Garashia/akane-character-3d)の生成コードを引き継ぎ、顔の寸法・目・口・耳を設定画に合わせて作り直しました。引き継いだ元のコードは `archive/prototype/src/akane/` にあります。
- 髪は、どの向きから見ても同じ1組の立体の束です。以前は見る角度に合わせて8枚の絵を入れ替えていましたが、回すと髪型が変わって見えるのでやめました。前髪と横の束は、正面と左右の斜め（約30°）の設定画の線をなぞり、その絵の画素を貼っています（`hair.py` の `traced`）。絵のない横と後ろは、分け目から流した約180本の束に、斜めの絵の線と色を写しています（`hair_side.py` の `Sides`）。すき間からのぞく下地にも、同じ束を頭の丸い面へ広げて描いた1枚を貼ります。
- 横と後ろの束は大小を混ぜ、先を細くして2〜3本に割り、曲がりは1回だけにします。後頭部は、つむじから渦を巻いて下りる上の層、中の層、首に沿う襟足の3層です。
- 髪の面は、頭の丸みに沿って下り、頬骨の下からはまっすぐ垂れます（`hair.py` の `hang`）。向こう側の毛束は頬の奥へ置き、斜めから見ても顔の輪郭を隠さないようにします。揺れは、毛束の長さと重力から求めた速さで動き、頬や頭には入りません（`rig.js`）。
- 後頭部と頭頂は、中央の線だけが尾根のように高くならないよう、頭の幅と奥行きに合う丸い断面で両わきを支えています（`hair.py` の `Shell`、`head.py` の `round_table`）。
- 顔と髪の陰影は、頭を包む楕円体の向きに寄せた光で塗ります。髪だけの奥行きの絵を先に描いておき、それを使って髪の影を顔へ落とします（`web/src/volume.js` と `toon.js` の `VOLUME`）。`uVol` を 0 にすると、陰影のない塗りに戻ります。
- 顔の輪郭は、素体図の寸法で作ってから、あごの直線を曲線に直し、頬を前へふくらませます（`head.py` の `soften`、強さは `params.py` の `soft` と `chin_soft`）。額・口まわり・あごは、顔の中央だけが尾根のように高くならないよう、正中線の両わきを前へ出しています（`round_table`、強さは `round_front`）。肌には頬のマップ（`face_lift.png`）を重ねます。R が影をおさえる強さ、G が頬のまるみ、B が影の境目の赤みです（`face_parts.py` の `paint_lift`、`toon.js`）。
- 顔の輪郭は、カメラの向きに合わせて少しだけ補正します。斜めから見た奥の頬、真横のあご先、上下から見たあごの3か所で、動く量は最大でも約3 mmです（形は `head.py` の `view_fields`、強さは `rig.js` の `contour`）。強さは正面で0になる三角関数だけで決めるので、途中で形が切り替わる角度がありません。
- 目は、目だけの設定画を「まつげと線」と「白目」に分け、間に瞳をはさんで1枚の面に貼ります（`eyes.py`）。瞳は元画像の目の部分だけを切り抜いた `src/suiren/art/` から作ります（`iris.py`）。表情では7種類の絵を切り替えます（`toon.js` の `eyeState`）。目の面は、目尻側を奥へ回して、斜めから見ても出っ張らないようにしています（`params.py` の `eye_roll`）。「虚ろ」は、瞳孔と光を消した別の瞳に替えます。
- 軍服は、部位ごとの寸法から立体を作り、4方向の絵を境目が目立たないように混ぜて貼っています（`uniform.py`）。
- 私服は、三つ揃い・燕尾服・ロングコート・ベストと前掛け・夜会のドレス・スモーキングの6着です。体を包む丸い立体から決まった距離に布の面を作り、襟・前立て・ポケット・折り返しを重ねます（`tailor.py`）。肩は、体と袖の立体をなめらかにつないだ形へ寄せ、わきの下は別々のままにします。布の絵は濃淡・柄・つやだけを持ち、色はブラウザで掛けます（`web/src/fits.js`）。[あかね 3D](https://github.com/Garashia/akane-character-3d)の服の作り方を参考に、寸法も形も睡蓮用に書き起こしました。
- ポーズ、視線、髪と服の揺れは、ブラウザ側で骨を動かしています（`rig.js`）。
- カメラが横へ回ると、首と頭と目をカメラの側へ向け、素直な横顔を見せないようにします（`rig.js` の `cheat` と `glance`）。真横からは、顔が約43°の斜めに見えます。画面の「こちらを見る」を切ると、体の向きのままになります。

## 作り直す手順

Python 3.11 と Node.js 20 以上を使います。

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
sudo apt-get install -y libomp5-18          # 拡大に使う（Ubuntu 24.04）
python tools/upscale.py                     # 設定画を 4 倍に拡大。省くと、ぼけた絵のまま作る
python src/build.py --release               # work/model と model/Suiren.blend を作る
python src/fits.py                          # 私服 6 着。名前を付けると 1 着だけ作る（例: python src/fits.py gown）
cd web && npm ci && node build.mjs          # docs/ を組み立てる
```

確認には次を使います。Playwright と Chromium が必要です。

```sh
node tools/check.mjs work/check             # スマホ幅と PC 幅で、操作とエラーを確かめる
node tools/check-fits.mjs work/check        # 全部の服と色、続けて押した時、読み込みに失敗した時
node tools/fitcheck.mjs                     # 6 つの姿勢を 8 方向から撮り、下の布が突き抜けていないか数える
node tools/shot.mjs work/a.png '[{"az":-45,"target":[0,1.64,0],"scale":0.28}]'
node tools/shot.mjs work/sil.png "$(cat tools/silhouette.json)" && python tools/silhouette.py
```

## 設定画と違うところ

- 真横・斜め後ろ・真後ろの髪は、斜めの絵の線を写した描き直しなので、束の並びが設定画と同じではありません。
- 髪をどの向きでも同じ形にしたため、斜めの設定画より後れ毛が少なく、正面の輪郭も設定画と少し違います。
- 横顔の鼻先は、設定画より後ろにあります。
- あご先は素体図より丸く、頬もふっくらさせています。口まわりも、素体図より中央をなだらかにしています。設定画は目安にして、不自然に尖る所は実際の顔の丸みを優先しました。
- 後ろの裾が、設定画より少し長くなっています。
- 正面の輪郭のずれは平均 5.2 mm、最大 42.0 mm です。
- GLB と `.blend` に入っているのは軍服姿です。向きに合わせた輪郭の補正は形（`ViewL` など4つ）だけが入っていて、自動では動きません。私服、頬のマップ、顔と髪の陰影（`volume.js`）は、ブラウザのビューアーだけで働きます。
