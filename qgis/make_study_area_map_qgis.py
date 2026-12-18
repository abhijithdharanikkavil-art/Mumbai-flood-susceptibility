# -*- coding: utf-8 -*-
"""Study-area map of ALL Greater Mumbai, with every building footprint, in QGIS 2.18.

Run (after steps 04, 05 and 06 of the python scripts):
  QGIS > Plugins > Python Console > type
      execfile(r"F:\\CAT_MODELING\\Mumbai_recreated flood susceptibility map\\qgis\\make_study_area_map_qgis.py")

It loads and styles the layers, saves the QGIS project and exports the finished map:
  qgis/Mumbai_study_area_map.qgs           the project (open it any time, style as you like)
  outputs/maps/study_area_mumbai_qgis.png  the map with legend, north arrow, scale bar

It REPLACES whatever project is open in QGIS (the old project file stays on disk).
Layers that are missing are skipped with a message. No single river is singled out.
"""
from __future__ import print_function

import os

from PyQt4.QtCore import QRectF, QSize, Qt
from PyQt4.QtGui import QColor, QFont, QImage, QPainter
from qgis.core import (QgsApplication, QgsColorRampShader, QgsComposerLabel,
                       QgsComposerLegend, QgsComposerLegendStyle, QgsComposerMap,
                       QgsComposerMapGrid, QgsComposerPicture, QgsComposerScaleBar, QgsComposition,
                       QgsCoordinateReferenceSystem, QgsFillSymbolV2,
                       QgsInvertedPolygonRenderer, QgsLineSymbolV2, QgsMapLayerRegistry,
                       QgsMapSettings, QgsMarkerSymbolV2, QgsPalLayerSettings, QgsProject,
                       QgsRasterLayer, QgsRasterShader, QgsRectangle,
                       QgsRuleBasedRendererV2, QgsSingleBandPseudoColorRenderer,
                       QgsSingleSymbolRendererV2, QgsVectorLayer)

try:                                    # inside QGIS the console provides iface
    from qgis.utils import iface
except ImportError:
    iface = None

# ------------------------------------------------------------------ settings
ROOT = (os.environ.get("MUMBAI_PROJECT_ROOT")
        or r"F:\CAT_MODELING\Mumbai_recreated flood susceptibility map")
DPI = 300                    # export resolution; use 200 for a quicker, smaller picture
FOOTPRINTS_FROM_SCALE = None  # None = footprints at every scale. A number such as 40000
#                               shows footprints only when zoomed in closer than 1:40000
#                               (the canvas is then much faster; the export is not affected
#                               when you leave this at None).
EPSG = 32643

PROC = os.path.join(ROOT, "data", "processed")
RAW = os.path.join(ROOT, "data", "raw")
OUT_MAPS = os.path.join(ROOT, "outputs", "maps")
QGIS_DIR = os.path.join(ROOT, "qgis")
P = {
    "boundary": os.path.join(RAW, "mumbai_boundary.gpkg"),
    "elevation": os.path.join(PROC, "elevation_30m.tif"),
    "density": os.path.join(PROC, "building_fraction_30m.tif"),
    "buildings": os.path.join(PROC, "buildings_mumbai.gpkg"),
    "osmq": os.path.join(PROC, "osm_for_qgis.gpkg"),    # made by 06: lines cut at the outline
    "osm": os.path.join(RAW, "osm", "mumbai_osm.gpkg"),
}
for folder in (OUT_MAPS, QGIS_DIR):
    if not os.path.isdir(folder):
        os.makedirs(folder)


# ------------------------------------------------------------------- helpers
def rgba(hex_colour, alpha=255):
    """'#1f4fd8' -> '31,79,216,255' (the text form QGIS 2.18 symbols understand)."""
    h = hex_colour.lstrip("#")
    return "%d,%d,%d,%d" % (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def exists(key, hint):
    if os.path.exists(P[key]):
        return True
    print("   [skip] %s missing - %s" % (os.path.basename(P[key]), hint))
    return False


def vector(path, layer, name):
    lyr = QgsVectorLayer("%s|layername=%s" % (path.replace("\\", "/"), layer), name, "ogr")
    if not lyr.isValid() or lyr.featureCount() == 0:
        print("   [skip] layer '%s' is empty or unreadable" % layer)
        return None
    return lyr


def line_rule(label, expr, colour, width):
    sym = QgsLineSymbolV2.createSimple({"color": rgba(colour), "width": str(width),
                                        "capstyle": "round"})
    return QgsRuleBasedRendererV2.Rule(sym, 0, 0, expr, label)


# ------------------------------------------------------------ project + CRS
registry = QgsMapLayerRegistry.instance()
registry.removeAllMapLayers()
project = QgsProject.instance()
project.clear()
crs = QgsCoordinateReferenceSystem(EPSG, QgsCoordinateReferenceSystem.EpsgCrsId)
project.writeEntry("SpatialRefSys", "/ProjectCRSProj4String", crs.toProj4())
project.writeEntry("SpatialRefSys", "/ProjectCrs", "EPSG:%d" % EPSG)
project.writeEntry("SpatialRefSys", "/ProjectCRSID", int(crs.srsid()))
project.writeEntry("SpatialRefSys", "/ProjectionsEnabled", 1)

layers_top_to_bottom = []       # (layer, show_in_legend)


def add(layer, legend=True, visible=True):
    if layer is None:
        return None
    registry.addMapLayer(layer, False)
    node = project.layerTreeRoot().addLayer(layer)
    node.setVisible(Qt.Checked if visible else Qt.Unchecked)
    layers_top_to_bottom.append((layer, legend and visible))
    return layer


print("1) loading layers from", ROOT)

# ------------------------------------------------------- 1 boundary (outline)
if not os.path.exists(P["boundary"]):
    raise RuntimeError("data/raw/mumbai_boundary.gpkg is missing - do Step 3 first.")
boundary = QgsVectorLayer(P["boundary"], u"Greater Mumbai boundary", "ogr")
boundary.setRendererV2(QgsSingleSymbolRendererV2(QgsFillSymbolV2.createSimple({
    "style": "no", "outline_color": rgba("#000000"), "outline_width": "0.5"})))
area_km2 = sum(f.geometry().area() for f in boundary.getFeatures()) / 1e6

# ------------------------------------------------------------- 2 place names
places = None
if exists("osm", "run 04_download_layers.py --only osm"):
    places = vector(P["osm"], "places", u"Suburbs")
if places is not None:
    places.setSubsetString(""""place" IN ('suburb','town','city')""")   # only the named areas
    places.setRendererV2(QgsSingleSymbolRendererV2(QgsMarkerSymbolV2.createSimple({
        "name": "circle", "color": rgba("#5a2d0c"), "size": "1.0", "outline_style": "no"})))
    pal = QgsPalLayerSettings()
    pal.readFromLayer(places)
    pal.enabled = True
    pal.isExpression = True
    pal.fieldName = u"""CASE WHEN "place" IN ('suburb','town','city') THEN "name" END"""
    pal.placement = QgsPalLayerSettings.AroundPoint
    pal.textFont = QFont("Arial", 6)
    pal.textColor = QColor(43, 22, 8)
    pal.bufferDraw = True
    pal.bufferSize = 0.7
    pal.bufferColor = QColor(255, 255, 255)
    pal.writeToLayer(places)

# ------------------------------------------------------------- 3 runway lines
runway = None
if exists("osmq", "run 06_export_for_qgis.py"):
    runway = vector(P["osmq"], "airport_runway", u"Runways")
if runway is not None:
    runway.setRendererV2(QgsSingleSymbolRendererV2(QgsLineSymbolV2.createSimple({
        "color": rgba("#000000"), "width": "0.5"})))

# ------------------------------------------------- 4 rivers, streams and drains
water = None
if exists("osmq", "run 06_export_for_qgis.py"):
    water = vector(P["osmq"], "waterways", u"Rivers, streams and drains")
if water is not None:
    root = QgsRuleBasedRendererV2.Rule(None)
    if water.fieldNameIndex("waterway") != -1:
        root.appendChild(line_rule(u"Rivers and streams", "ELSE", "#1f4fd8", 0.35))
        root.appendChild(line_rule(u"Drains and canals",
                                   """"waterway" IN ('drain','ditch','canal')""", "#6f93e6", 0.15))
    else:
        root.appendChild(line_rule(u"Waterways", "ELSE", "#1f4fd8", 0.3))
    water.setRendererV2(QgsRuleBasedRendererV2(root))

# ------------------------------------------------------------------ 5 roads
roads = None
if exists("osmq", "run 06_export_for_qgis.py"):
    roads = vector(P["osmq"], "roads_major", u"Main roads")
if roads is not None:
    roads.setRendererV2(QgsSingleSymbolRendererV2(QgsLineSymbolV2.createSimple({
        "color": rgba("#707070"), "width": "0.2"})))

# --------------------------------------------------- 6 building footprints
footprints = None
if exists("buildings", "run 06_export_for_qgis.py"):
    footprints = vector(P["buildings"], "buildings", u"Building footprints")
if footprints is not None:
    footprints.setRendererV2(QgsSingleSymbolRendererV2(QgsFillSymbolV2.createSimple({
        "color": rgba("#262626"), "outline_style": "no"})))
    n_buildings = footprints.featureCount()
    footprints.setLayerName(u"Building footprints (%s)" % format(n_buildings, ","))
    if FOOTPRINTS_FROM_SCALE:
        footprints.setScaleBasedVisibility(True)
        footprints.setMinimumScale(0)
        footprints.setMaximumScale(float(FOOTPRINTS_FROM_SCALE))
else:
    n_buildings = 0

# ------------------------------------------------------------ 7 airport area
airport = None
if exists("osmq", "run 06_export_for_qgis.py"):
    airport = vector(P["osmq"], "airport_area", u"Airport")
if airport is not None:
    airport.setRendererV2(QgsSingleSymbolRendererV2(QgsFillSymbolV2.createSimple({
        "color": rgba("#d9d9d9", 230), "outline_color": rgba("#808080"), "outline_width": "0.2"})))

# --------------------------------------------------- 8 white veil outside Mumbai
veil = QgsVectorLayer(P["boundary"], u"Outside Mumbai (veil)", "ogr")
veil.setRendererV2(QgsInvertedPolygonRenderer(QgsSingleSymbolRendererV2(
    QgsFillSymbolV2.createSimple({"color": rgba("#ffffff", 150), "outline_style": "no"}))))

# ------------------------------------------------ 9 building density (optional)
density = None
if exists("density", "run 05_make_study_area_map.py"):
    density = QgsRasterLayer(P["density"], u"Building density (30 m cells)")

# ---------------------------------------------------------------- 10 elevation
elevation = None
if exists("elevation", "run 05_make_study_area_map.py"):
    elevation = QgsRasterLayer(P["elevation"], u"Elevation (m)")
if elevation is None or not elevation.isValid():
    raise RuntimeError("elevation_30m.tif is missing - run scripts\\05_make_study_area_map.py first.")
steps = [(0.5, "#8fbcdb", u"0 (sea level)"), (10, "#cfe8c8", u"0.5 to 10"),
         (20, "#f6f3c4", u"10 to 20"), (40, "#fcd7a2", u"20 to 40"),
         (80, "#f3a582", u"40 to 80"), (160, "#d6604d", u"80 to 160"),
         (320, "#a8421f", u"160 to 320"), (float("inf"), "#6b2b0f", u"above 320")]
ramp = QgsColorRampShader()
ramp.setColorRampType(QgsColorRampShader.DISCRETE)
ramp.setColorRampItemList([QgsColorRampShader.ColorRampItem(v, QColor(c), lab) for v, c, lab in steps])
shader = QgsRasterShader()
shader.setRasterShaderFunction(ramp)
renderer = QgsSingleBandPseudoColorRenderer(elevation.dataProvider(), 1, shader)
renderer.setClassificationMin(0)
renderer.setClassificationMax(400)
elevation.setRenderer(renderer)

if density is not None and density.isValid():
    dshader = QgsRasterShader()
    dramp = QgsColorRampShader()
    dramp.setColorRampType(QgsColorRampShader.INTERPOLATED)
    dramp.setColorRampItemList([
        QgsColorRampShader.ColorRampItem(0.0, QColor(255, 255, 255, 0), u"0"),
        QgsColorRampShader.ColorRampItem(0.5, QColor(51, 51, 51, 230), u"50 % or more")])
    dshader.setRasterShaderFunction(dramp)
    drenderer = QgsSingleBandPseudoColorRenderer(density.dataProvider(), 1, dshader)
    drenderer.setClassificationMin(0.0)
    drenderer.setClassificationMax(0.5)
    density.setRenderer(drenderer)
else:
    density = None

# ---------------------------------------------- add to the project, top first
add(boundary)
add(places, legend=False)
add(runway, legend=False)
add(water)
add(roads)
add(footprints)
add(airport)
add(veil, legend=False)
add(density, legend=False, visible=False)   # tick it on in QGIS if you want the density
add(elevation)
n_loaded = len(layers_top_to_bottom)
print("   %d layers loaded, boundary area %.0f km2, %s building footprints"
      % (n_loaded, area_km2, format(n_buildings, ",")))
print("   loaded: " + ", ".join(l.name().encode("ascii", "replace") for l, _ in layers_top_to_bottom))
if n_loaded < 10:
    print("   NOTE: fewer than 10 layers - look above for the [skip] lines (a missing file "
          "usually means step 04, 05 or 06 has not been run yet).")

# map extent = the 30 m grid (the elevation raster)
extent = QgsRectangle(elevation.extent())
ids_top_to_bottom = [l.id() for l, _ in layers_top_to_bottom
                     if project.layerTreeRoot().findLayer(l.id()).isVisible()]

if iface is not None:
    canvas = iface.mapCanvas()
    canvas.setCrsTransformEnabled(True)
    canvas.setDestinationCrs(crs)
    canvas.setExtent(extent)
    canvas.refresh()

PROJECT_FILE = os.path.join(QGIS_DIR, "Mumbai_study_area_map.qgs")
project.setFileName(PROJECT_FILE)
project.write()
print("2) project saved:", PROJECT_FILE)

# ============================================================ print layout
print("3) building the layout and exporting the picture (can take a few minutes) ...")
FRAME_X, FRAME_Y, FRAME_W = 22.0, 30.0, 185.0
FRAME_H = round(FRAME_W * extent.height() / extent.width(), 1)
PAGE_W, PAGE_H = 297.0, FRAME_Y + FRAME_H + 22.0
COL_X = FRAME_X + FRAME_W + 8.0           # right-hand column with legend etc.
COL_W = PAGE_W - COL_X - 6.0

ms = QgsMapSettings()
ms.setCrsTransformEnabled(True)
ms.setDestinationCrs(crs)
ms.setLayers(ids_top_to_bottom)
ms.setExtent(extent)
ms.setOutputSize(QSize(int(FRAME_W / 25.4 * DPI), int(FRAME_H / 25.4 * DPI)))

comp = QgsComposition(ms)
comp.setPaperSize(PAGE_W, PAGE_H)
comp.setPrintResolution(DPI)

cmap = QgsComposerMap(comp, FRAME_X, FRAME_Y, FRAME_W, FRAME_H)
cmap.setNewExtent(extent)
cmap.setLayerSet(ids_top_to_bottom)
cmap.setKeepLayerSet(True)
cmap.setFrameEnabled(True)
cmap.setBackgroundColor(QColor("#8fbcdb"))
comp.addComposerMap(cmap)

# lon/lat ticks around the frame
try:
    grid = cmap.grid()
    grid.setEnabled(True)
    grid.setCrs(QgsCoordinateReferenceSystem(4326, QgsCoordinateReferenceSystem.EpsgCrsId))
    grid.setIntervalX(0.05)
    grid.setIntervalY(0.05)
    G = QgsComposerMapGrid
    grid.setStyle(G.FrameAnnotationsOnly)  # ticks and numbers at the edge, no lines across the map
    grid.setFrameStyle(G.Zebra)
    grid.setFrameWidth(1.2)
    grid.setAnnotationEnabled(True)
    grid.setAnnotationFont(QFont("Arial", 8))
    grid.setAnnotationFormat(G.DecimalWithSuffix)
    grid.setAnnotationPrecision(2)
    grid.setAnnotationPosition(G.OutsideMapFrame, G.Left)
    grid.setAnnotationPosition(G.OutsideMapFrame, G.Bottom)
    grid.setAnnotationPosition(G.Disabled, G.Right)
    grid.setAnnotationPosition(G.Disabled, G.Top)
    grid.setAnnotationDirection(G.Vertical, G.Left)
    grid.setAnnotationDirection(G.Horizontal, G.Bottom)
except Exception as err:                  # the picture is still fine without ticks
    print("   (lon/lat ticks skipped: %s)" % err)


def label(text, x, y, w, h, size, bold=False, align=Qt.AlignLeft):
    lab = QgsComposerLabel(comp)
    lab.setText(text)
    font = QFont("Arial", size)
    font.setBold(bold)
    lab.setFont(font)
    lab.setHAlign(align)
    lab.setVAlign(Qt.AlignTop)
    lab.setSceneRect(QRectF(x, y, w, h))
    comp.addComposerLabel(lab)
    return lab


label(u"Study area: Greater Mumbai, India", 0, 7, PAGE_W, 12, 26, True, Qt.AlignHCenter)
label(u"UTM zone 43N (EPSG:%d) \u00b7 boundary area %.0f km\u00b2 \u00b7 %s building footprints"
      % (EPSG, area_km2, format(n_buildings, ",")), 0, 19, PAGE_W, 7, 12, False, Qt.AlignHCenter)

# legend (only the layers meant for it)
legend = QgsComposerLegend(comp)
legend.setAutoUpdateModel(False)
lroot = legend.modelV2().rootGroup()
lroot.removeAllChildren()
for lyr, in_legend in layers_top_to_bottom:
    if in_legend:
        lroot.addLayer(lyr)
legend.setTitle(u"Legend")
legend.setStyleFont(QgsComposerLegendStyle.Title, QFont("Arial", 13, QFont.Bold))
legend.setStyleFont(QgsComposerLegendStyle.Subgroup, QFont("Arial", 10, QFont.Bold))
legend.setStyleFont(QgsComposerLegendStyle.SymbolLabel, QFont("Arial", 9))
legend.setSceneRect(QRectF(COL_X, FRAME_Y + 26, COL_W, 150))
comp.addComposerLegend(legend)

# north arrow
arrow = None
for folder in QgsApplication.svgPaths():
    cand = os.path.join(folder, "arrows", "NorthArrow_02.svg")
    if os.path.exists(cand):
        arrow = cand
        break
if arrow:
    pic = QgsComposerPicture(comp)
    pic.setSceneRect(QRectF(COL_X + COL_W - 22, FRAME_Y, 20, 22))
    pic.setPictureFile(arrow) if hasattr(pic, "setPictureFile") else pic.setPicturePath(arrow)
    comp.addItem(pic)
else:
    label(u"N \u2191", COL_X + COL_W - 22, FRAME_Y, 20, 12, 20, True, Qt.AlignHCenter)

# scale bar (true length for this map scale)
bar = QgsComposerScaleBar(comp)
bar.setComposerMap(cmap)
bar.setStyle("Single Box")
bar.setUnits(QgsComposerScaleBar.MapUnits)        # the map is in metres ...
bar.setNumMapUnitsPerScaleBarUnit(1000.0)          # ... so 1000 m = 1 km on the bar
bar.setNumSegmentsLeft(0)
bar.setNumSegments(2)
bar.setNumUnitsPerSegment(4000.0)                  # each segment = 4000 m = 4 km
bar.setUnitLabeling(u"km")
bar.setItemPosition(COL_X, FRAME_Y + FRAME_H - 62)
comp.addComposerScaleBar(bar)
label(u"Scale", COL_X, FRAME_Y + FRAME_H - 70, 40, 7, 11, True)

# credits
label(u"Data: OpenStreetMap contributors\n(boundary, rivers, roads, places, airport);\n"
      u"Overture Maps Foundation (buildings);\nCopernicus GLO-30 (elevation).\n"
      u"Map made in QGIS 2.18.", COL_X, FRAME_Y + FRAME_H - 30, COL_W, 28, 8)

# ----------------------------------------------------------------- export
png = os.path.join(OUT_MAPS, "study_area_mumbai_qgis.png")
image = comp.printPageAsRaster(0)
image.save(png, "png")
print("4) map saved:", png, " (%d x %d px)" % (image.width(), image.height()))
print("DONE. In QGIS you can open", PROJECT_FILE, "to restyle anything.")
