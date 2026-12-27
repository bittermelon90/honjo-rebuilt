# 出典と、借りている物

このコースは非公式の作品です。本庄サーキット、Kunos Simulazioni とは関係がなく、承認も受けていません。名前と商標はそれぞれの持ち主のものです。

## 国土地理院

出典：国土地理院「地理院タイル」を加工して作成
（シームレス空中写真、標高タイル DEM1A・DEM5A）

- 地理院タイル一覧：https://maps.gsi.go.jp/development/ichiran.html
- 国土地理院コンテンツ利用規約：https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html

加工した内容：タイルをつなぐ、座標を変える、路面の部分をなめらかにする、立体にする、遠くの地面の絵に使う。
標高タイルは元のまま、空中写真はつないだ1枚の絵にして `reference/` に入れてあります。1枚ずつの取得元は `reference/download_manifest.json` にあります。
この作品は国土地理院が作った物ではありません。

## 位置の基準

コースの原点の緯度・経度は、[Drogger GPS の検知ポイント一覧](https://www.bizstation.jp/ja/drogger/topics/gps_detect_points.html)にある本庄サーキットの値です。

## 位置・寸法・色の数字

車載動画と空から撮った写真から、線・縁石・建物の位置、高さ、色を**数字として**読み取りました。
動画・写真そのもの、その切り抜き、走行記録（GPS）は入っていません。植物・舗装・建物の絵は、すべて計算と Blender で作った物です。

## 看板の会社名

コースの看板（BRIDGESTONE、DUNLOP、WAKO'S、B.R.M、TOA）は、実際のコースの景色を再現するために、見た目をまねて描き起こした物です。各社のロゴのファイルは使っていません。
名前とマークは各社の商標です。各社の提供や推薦を受けた物ではありません。載せてほしくない場合は Issues で知らせてください。外します。

## 形式を調べるときに読んだ資料

KN5 と AI ラインの書き出しは自作です。形式を知るために次の資料を読みました（コードは入れていません）。

- https://github.com/gro-ove/actools
- https://github.com/KinG-InFeT/blender-assetto-corsa-track-generator
- https://github.com/I-Rinka/blender-assetto-corsa-tools
- https://github.com/ac-custom-shaders-patch/acc-extension-config
- https://site.hagn.io/assettocorsa/modding/tracks

---

Unofficial fan work, not affiliated with or endorsed by the circuit or Kunos Simulazioni. Terrain and distant ground: made by processing GSI Tiles (Geospatial Information Authority of Japan). Positions, sizes and colours were read as numbers from video and photos; no video, photo or GPS log is included. Company names on the boards are drawn after the real ones; they are trademarks of their owners, who neither sponsor nor endorse this work, and will be removed on request.
