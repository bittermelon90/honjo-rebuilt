# Honjo Rebuilt

埼玉県の本庄サーキットを Assetto Corsa で走るための、自作のコースです。実際に走る前の練習に使えるように、コーナーの形・縁石・路面の高さを測って作りました。

作者：bittermelon90（X / Twitter：[@bittermelon93](https://x.com/bittermelon93)）

**非公式の作品です。** 本庄サーキット、Kunos Simulazioni とは関係ありません。

![コース全体](docs/images/overview.jpg)

| | |
|---|---|
| ![S字](docs/images/esses.jpg) | ![最終コーナー](docs/images/final.jpg) |
| ![ホームストレート](docs/images/straight.jpg) | ![看板の前](docs/images/boards.jpg) |

## 入れ方

1. 右側の **Releases** から `honjo_rebuilt_v1.0.0.zip` をダウンロードします。
2. Content Manager を使っている人は、ZIP をそのまま画面にドラッグして入れます。
   使っていない人は、ZIP の中の `content` フォルダを、Assetto Corsa のフォルダ（`steamapps/common/assettocorsa`）に重ねてコピーします。
3. ゲームでは **Honjo Circuit (Rebuilt)** という名前で出ます。

Custom Shaders Patch（CSP）はなくても走れます。入れていると芝が立体になります。

## コースの改善点を見つけた方へ

直したい箇所があれば、Pull Request を送ってもらえるとありがたいです。Issue も暇な時に対応するかもしれません。
作成時の測り方と、推定で作った所は [docs/TRACK.md](docs/TRACK.md) にあります。作り直すための手順は [docs/BUILD.md](docs/BUILD.md) にあります。
よしなに！

## 使ってよい範囲

**[MIT License](LICENSE)** です。

ただし、次の物は MIT には含まれません。

1. 地形と遠くの地面の絵（国土地理院の地理院タイルから作った所）
2. 看板の会社名とマーク、本庄サーキットの名前

出典の一覧は [CREDITS.md](CREDITS.md) にあります。

地形と遠くの景色は、国土地理院「[地理院タイル](https://maps.gsi.go.jp/development/ichiran.html)（シームレス空中写真・標高タイル）」を加工して作成しました。

スクリプトは AI（Claude Code）が書きました。

---

## English

A self-made track for driving Honjo Circuit (Saitama, Japan) in Assetto Corsa. It was built for practising before driving the real course, with the corner shapes, kerbs and road height measured.

Author: bittermelon90 (X / Twitter: [@bittermelon93](https://x.com/bittermelon93))

**This is an unofficial work.** It is not affiliated with Honjo Circuit or Kunos Simulazioni.

### Install

1. Download `honjo_rebuilt_v1.0.0.zip` from **Releases** on the right.
2. With Content Manager, drag the ZIP onto its window.
   Without it, copy the `content` folder in the ZIP over your Assetto Corsa folder (`steamapps/common/assettocorsa`).
3. In the game it appears as **Honjo Circuit (Rebuilt)**.

Custom Shaders Patch (CSP) is not required. With it, the grass becomes 3D.

### Found something to improve?

Pull requests are very welcome. I may also look at issues when I have time.
How the track was measured, and which parts are estimated, is in [docs/TRACK.md](docs/TRACK.md). The steps to rebuild it are in [docs/BUILD.md](docs/BUILD.md) (Japanese).

### Licence

**[MIT License](LICENSE).**

These are not covered by MIT:

1. The terrain and distant ground imagery (made from GSI Tiles by the Geospatial Information Authority of Japan)
2. Company names and marks on the boards, and the name of Honjo Circuit

See [CREDITS.md](CREDITS.md) for all sources.

Terrain and distant scenery were made by processing GSI "[Tiles](https://maps.gsi.go.jp/development/ichiran.html)" (seamless aerial photos and elevation tiles).

The scripts were written by AI (Claude Code).
