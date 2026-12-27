# 作り直し方

Python のスクリプトがゲーム用のファイル（KN5 など）を直接書き出します。3Dソフトは必要ありません（草や木の絵を作り直すときだけ Blender を使います）。

Windows 11、Python 3.12 で確かめています。看板の文字に Windows の Arial とメイリオを使います。

## 準備

```powershell
python -m pip install -r source/requirements.txt
```

[Releases](../../../releases) から `honjo_source_textures_v1.0.0.zip` をダウンロードして、このフォルダに重ねて展開します（`source/textures/baked/` に、草・木・地面・舗装の絵が入ります）。

## 作る

```powershell
python source/build_track.py
python source/build_navigation.py
python source/validate_track.py
python source/validate_edges.py
```

`content/tracks/honjo_rebuilt/` ができます（約3分）。ゲームの `content/tracks` にコピーしてください。

| 直したい物 | 場所 |
|---|---|
| 舗装の外周、芝の島、縁石、白線 | `source/layout_trace.json`（`gsi_orthophoto.png` の画素の座標。縁石は高さ・幅・断面つき） |
| 路面の段差 | `source/road_relief.json` |
| 壁、保護材、小物 | `source/roadside.py` `source/props.py` |
| ピットと建物 | `source/pit_area.py` `source/final_area.py` |
| 草、木、土の山 | `source/vegetation.py` `source/land_cover.py` |
| 周りの景色 | `source/surroundings.py` `source/scenery.py` |
| グリップ（`surfaces.ini`） | `source/build_track.py` |
| CSP の設定 | `source/lighting.py` |
| 看板の文字 | `source/build_track.py` の `BRIDGESTONE`、`source/pit_area.py` の `BRIDGESTONE` `WAKO'S` `TOA`、`source/props.py` の `DUNLOP` `B.R.M` |

座標は、X が東、Y が上、Z が南、単位はメートル。原点は `reference/georeference.json` にあります。

### 絵から作り直すとき

```powershell
blender -b --factory-startup --python source/foliage_blender.py -- kunugi tuft_a g_grass
python source/make_foliage.py
python source/make_ground.py details
python source/make_ground.py near
python source/make_ground.py far
python source/make_ground.py road
python source/make_grass_fx.py
```

1行目の最後には、作りたい絵の名前を並べます。名前の一覧は `foliage_blender.py` の `TREES` `SPRAYS` `WILD` `WEEDS` `TUFTS` `BROAD` `GROUND` にあります（2行目から下を動かすには、全部の絵が要ります）。
