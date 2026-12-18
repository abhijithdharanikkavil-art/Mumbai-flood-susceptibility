# -*- coding: utf-8 -*-
"""Severity-of-risk map of ALL Greater Mumbai, drawn on the same QGIS study-area map (QGIS 2.18).

Run (after step 36 of the python scripts):
  QGIS > Plugins > Python Console > type
      execfile(r"F:\\CAT_MODELING\\Mumbai_recreated flood susceptibility map\\qgis\\make_severity_map_qgis.py")

Same base as make_study_area_map_qgis.py (elevation, rivers, roads, place names, airport, footprints),
plus the results of step 36:
  * red dots  = the 39,354 most exposed buildings (top 10 % by terrain flood probability);
                dot colour = severity of the ward (light red = Low ... dark red = Very high)
  * ward fill = the same four colours, very light; ward lines; label = ward name + % of its buildings most exposed
It writes (nothing old is overwritten; a time stamp is added if the name already exists):
  qgis/Mumbai_severity_map.qgs                   the project (open it any time, restyle as you like)
  outputs/maps/severity_of_risk_mumbai_qgis.png  the map with legend, north arrow, scale bar

It REPLACES whatever project is open in QGIS. Words used: "relative terrain exposure", NOT "flooded buildings".
"""
from __future__ import print_function

import os
import time

from PyQt4.QtCore import QRectF, QSize, Qt
from PyQt4.QtGui import QColor, QFont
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
DPI = int(os.environ.get("MUMBAI_MAP_DPI", "300"))   # 300 = final picture; 100 = quick test
SHOW_FOOTPRINTS = True       # False = leave out the 395,492 dark building shapes (the red dots stand out more)
SHOW_PLACE_NAMES = True      # small suburb names as in the study-area map
DOT_SIZE = 0.8               # size of a red dot in mm on the page
WARD_FILL_ALPHA = 20         # 0-255, how strong the ward colour is (0 = ward lines only, base map untouched)
EPSG = 32643

PROC = os.path.join(ROOT, "data", "processed")
RAW = os.path.join(ROOT, "data", "raw")
OUT_MAPS = os.path.join(ROOT, "outputs", "maps")
QGIS_DIR = os.path.join(ROOT, "qgis")
P = {
    "boundary": os.path.join(RAW, "mumbai_boundary.gpkg"),
    "elevation": os.path.join(PROC, "elevation_30m.tif"),
    "buildings": os.path.join(PROC, "buildings_mumbai.gpkg"),
    "osmq": os.path.join(PROC, "osm_for_qgis.gpkg"),
    "osm": os.path.join(RAW, "osm", "mumbai_osm.gpkg"),
    "wards": os.path.join(PROC, "wards_relative_exposure.gpkg"),
    "dots": os.path.join(PROC, "buildings_most_exposed_points.gpkg"),
}
for folder in (OUT_MAPS, QGIS_DIR):
    if not os.path.isdir(folder):
        os.makedirs(folder)

# the four severities (share of the ward's buildings that are most exposed; 10 % = city average)
SEVERITY = [u"Low", u"Moderate", u"High", u"Very high"]
SEV_TEXT = [u"in a Low ward (under 5 %)", u"in a Moderate ward (5 to 10 %)",
            u"in a High ward (10 to 20 %)", u"in a Very high ward (20 % +)"]
SEV_COLOURS = ["#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]


# ------------------------------------------------------------------- helpers
def rgba(hex_colour, alpha=255):
    """'#1f4fd8' -> '31,79,216,255' (the text form QGIS 2.18 symbols understand)."""
    h = hex_colour.lstrip("#")
    return "%d,%d,%d,%d" % (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def new_name(path):
    """Never overwrite an earlier output: add a time stamp when the file already exists."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    return "%s_%s%s" % (stem, time.strftime("%H%M%S"), ext)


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
if not (os.path.exists(P["wards"]) and os.path.exists(P["dots"])):
    raise RuntimeError("wards_relative_exposure.gpkg / buildings_most_exposed_points.gpkg are missing - "
                       "run scripts\\36_buildings_relative_exposure.py first.")

# ------------------------------------------------------- 1 boundary (outline)
if not os.path.exists(P["boundary"]):
    raise RuntimeError("data/raw/mumbai_boundary.gpkg is missing - do Step 3 first.")
boundary = QgsVectorLayer(P["boundary"], u"Greater Mumbai boundary", "ogr")
boundary.setRendererV2(QgsSingleSymbolRendererV2(QgsFillSymbolV2.createSimple({
    "style": "no", "outline_color": rgba("#000000"), "outline_width": "0.5"})))
area_km2 = sum(f.geometry().area() for f in boundary.getFeatures()) / 1e6

# ------------------------------------------------- 2 wards: tint, lines and labels
wards = vector(P["wards"], "wards", u"Wards")
sev_of_ward = {}
if wards is not None:
    root = QgsRuleBasedRendererV2.Rule(None)
    for name, colour in zip(SEVERITY, SEV_COLOURS):
        sym = QgsFillSymbolV2.createSimple({"color": rgba(colour, WARD_FILL_ALPHA),
                                            "outline_color": rgba("#4d4d4d"), "outline_width": "0.3"})
        root.appendChild(QgsRuleBasedRendererV2.Rule(sym, 0, 0, u""""severity" = '%s'""" % name, name))
    wards.setRendererV2(QgsRuleBasedRendererV2(root))
    for f in wards.getFeatures():
        sev_of_ward[f["ward"]] = f["severity"]
    pal = QgsPalLayerSettings()
    pal.readFromLayer(wards)
    pal.enabled = True
    pal.isExpression = True
    pal.fieldName = u""""ward" || ' ward' || '\\n' || to_string(round("pct_exposed", 0)) || ' %'"""
    pal.placement = QgsPalLayerSettings.OverPoint
    pal.textFont = QFont("Arial", 9, QFont.Bold)
    pal.textColor = QColor(20, 20, 20)
    pal.bufferDraw = True
    pal.bufferSize = 1.0
    pal.bufferColor = QColor(255, 255, 255)
    pal.priority = 10
    try:
        pal.centroidInside = True
    except Exception:
        pass
    pal.writeToLayer(wards)

# ----------------------------------------- 3 the most exposed buildings (red dots)
dots = vector(P["dots"], "points", u"Most exposed buildings")
n_dots = 0
if dots is not None:
    n_dots = dots.featureCount()
    root = QgsRuleBasedRendererV2.Rule(None)
    for name, text, colour in zip(SEVERITY, SEV_TEXT, SEV_COLOURS):
        in_list = ", ".join(u"'%s'" % w for w, s in sorted(sev_of_ward.items()) if s == name)
        if not in_list:
            continue
        sym = QgsMarkerSymbolV2.createSimple({"name": "circle", "color": rgba(colour, 235), "size": str(DOT_SIZE),
                                              "outline_color": rgba("#ffffff", 200), "outline_width": "0.06"})
        root.appendChild(QgsRuleBasedRendererV2.Rule(sym, 0, 0, u""""ward" IN (%s)""" % in_list, text))
    dots.setRendererV2(QgsRuleBasedRendererV2(root))
    dots.setLayerName(u"Most exposed buildings (%s)" % format(n_dots, ","))

# ------------------------------------------------------------- 4 place names
places = None
if SHOW_PLACE_NAMES and exists("osm", "run 04_download_layers.py --only osm"):
    places = vector(P["osm"], "places", u"Suburbs")
if places is not None:
    places.setSubsetString(""""place" IN ('suburb','town','city')""")
    places.setRendererV2(QgsSingleSymbolRendererV2(QgsMarkerSymbolV2.createSimple({
        "name": "circle", "color": rgba("#5a2d0c"), "size": "0.8", "outline_style": "no"})))
    pal2 = QgsPalLayerSettings()
    pal2.readFromLayer(places)
    pal2.enabled = True
    pal2.isExpression = True
    pal2.fieldName = u"""CASE WHEN "place" IN ('suburb','town','city') THEN "name" END"""
    pal2.placement = QgsPalLayerSettings.AroundPoint
    pal2.textFont = QFont("Arial", 6)
    pal2.textColor = QColor(43, 22, 8)
    pal2.bufferDraw = True
    pal2.bufferSize = 0.7
    pal2.bufferColor = QColor(255, 255, 255)
    pal2.writeToLayer(places)

# ------------------------------------------------------------- 5 runway lines
runway = None
if exists("osmq", "run 06_export_for_qgis.py"):
    runway = vector(P["osmq"], "airport_runway", u"Runways")
if runway is not None:
    runway.setRendererV2(QgsSingleSymbolRendererV2(QgsLineSymbolV2.createSimple({
        "color": rgba("#000000"), "width": "0.5"})))

# ------------------------------------------------- 6 rivers, streams and drains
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

# ------------------------------------------------------------------ 7 roads
roads = None
if exists("osmq", "run 06_export_for_qgis.py"):
    roads = vector(P["osmq"], "roads_major", u"Main roads")
if roads is not None:
    roads.setRendererV2(QgsSingleSymbolRendererV2(QgsLineSymbolV2.createSimple({
        "color": rgba("#707070"), "width": "0.2"})))

# --------------------------------------------------- 8 building footprints
footprints = None
n_buildings = 0
if exists("buildings", "run 06_export_for_qgis.py"):
    footprints = vector(P["buildings"], "buildings", u"Building footprints")
if footprints is not None:
    n_buildings = footprints.featureCount()
    footprints.setRendererV2(QgsSingleSymbolRendererV2(QgsFillSymbolV2.createSimple({
        "color": rgba("#262626"), "outline_style": "no"})))
    footprints.setLayerName(u"Building footprints (%s)" % format(n_buildings, ","))

# ------------------------------------------------------------ 9 airport area
airport = None
if exists("osmq", "run 06_export_for_qgis.py"):
    airport = vector(P["osmq"], "airport_area", u"Airport")
if airport is not None:
    airport.setRendererV2(QgsSingleSymbolRendererV2(QgsFillSymbolV2.createSimple({
        "color": rgba("#d9d9d9", 230), "outline_color": rgba("#808080"), "outline_width": "0.2"})))

# --------------------------------------------------- 10 white veil outside Mumbai
veil = QgsVectorLayer(P["boundary"], u"Outside Mumbai (veil)", "ogr")
veil.setRendererV2(QgsInvertedPolygonRenderer(QgsSingleSymbolRendererV2(
    QgsFillSymbolV2.createSimple({"color": rgba("#ffffff", 150), "outline_style": "no"}))))

# ---------------------------------------------------------------- 11 elevation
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

# ---------------------------------------------- add to the project, top first
add(boundary)
add(dots)                                   # red dots above everything except the outline
add(places, legend=False)
add(runway, legend=False)
add(water)
add(roads)
add(footprints, visible=SHOW_FOOTPRINTS)
add(airport)
add(wards, legend=False)                    # light ward tint + ward lines + labels
add(veil, legend=False)
add(elevation)
n_loaded = len(layers_top_to_bottom)
print("   %d layers loaded, boundary area %.0f km2, %s building footprints, %s most exposed buildings"
      % (n_loaded, area_km2, format(n_buildings, ","), format(n_dots, ",")))
print("   loaded: " + ", ".join(l.name().encode("ascii", "replace") for l, _ in layers_top_to_bottom))
if n_loaded < 10:
    print("   NOTE: fewer than 10 layers - look above for the [skip] lines.")

extent = QgsRectangle(elevation.extent())
ids_top_to_bottom = [l.id() for l, _ in layers_top_to_bottom
                     if project.layerTreeRoot().findLayer(l.id()).isVisible()]

if iface is not None:
    canvas = iface.mapCanvas()
    canvas.setCrsTransformEnabled(True)
    canvas.setDestinationCrs(crs)
    canvas.setExtent(extent)
    canvas.refresh()

PROJECT_FILE = new_name(os.path.join(QGIS_DIR, "Mumbai_severity_map.qgs"))
project.setFileName(PROJECT_FILE)
project.write()
print("2) project saved:", PROJECT_FILE)

# ============================================================ print layout
print("3) building the layout and exporting the picture (can take a few minutes) ...")
FRAME_X, FRAME_Y, FRAME_W = 22.0, 30.0, 185.0
FRAME_H = round(FRAME_W * extent.height() / extent.width(), 1)
PAGE_W, PAGE_H = 297.0, FRAME_Y + FRAME_H + 22.0
COL_X = FRAME_X + FRAME_W + 8.0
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

try:                                    # lon/lat ticks around the frame
    grid = cmap.grid()
    grid.setEnabled(True)
    grid.setCrs(QgsCoordinateReferenceSystem(4326, QgsCoordinateReferenceSystem.EpsgCrsId))
    grid.setIntervalX(0.05)
    grid.setIntervalY(0.05)
    G = QgsComposerMapGrid
    grid.setStyle(G.FrameAnnotationsOnly)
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
except Exception as err:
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


label(u"Flood exposure severity by ward: Greater Mumbai, India", 0, 7, PAGE_W, 12, 24, True, Qt.AlignHCenter)
label(u"Most exposed buildings = top 10 %% by terrain flood probability \u00b7 %s of %s buildings \u00b7 "
      u"ward severity = share of its buildings most exposed" % (format(n_dots, ","), format(n_buildings, ",")),
      0, 19, PAGE_W, 7, 11, False, Qt.AlignHCenter)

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

bar = QgsComposerScaleBar(comp)
bar.setComposerMap(cmap)
bar.setStyle("Single Box")
bar.setUnits(QgsComposerScaleBar.MapUnits)
bar.setNumMapUnitsPerScaleBarUnit(1000.0)
bar.setNumSegmentsLeft(0)
bar.setNumSegments(2)
bar.setNumUnitsPerSegment(4000.0)
bar.setUnitLabeling(u"km")
bar.setItemPosition(COL_X, FRAME_Y + FRAME_H - 80)
comp.addComposerScaleBar(bar)
label(u"Scale", COL_X, FRAME_Y + FRAME_H - 88, 40, 7, 11, True)

label(u"How to read: a ward label shows the ward name and\nthe % of its buildings that are most exposed\n"
      u"(10 % = city average). Dot colour = severity of the\nward. This is relative terrain exposure (mostly\n"
      u"low ground), not a count of flooded buildings.\n\n"
      u"Model: XGBoost on terrain, trained on Sentinel-1\nflood labels 2017-2025.\n"
      u"Data: OpenStreetMap contributors; Overture Maps\nFoundation (buildings); Copernicus GLO-30.\n"
      u"Map made in QGIS 2.18.", COL_X, FRAME_Y + FRAME_H - 58, COL_W, 56, 8)

png = new_name(os.path.join(OUT_MAPS, "severity_of_risk_mumbai_qgis.png"))
image = comp.printPageAsRaster(0)
image.save(png, "png")
print("4) map saved:", png, " (%d x %d px)" % (image.width(), image.height()))
print("DONE. In QGIS you can open", PROJECT_FILE, "to restyle anything.")
