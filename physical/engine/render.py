"""Render two metal views of the streamed engine using KLayout."""
import sys
import klayout.db as db
import klayout.lay as lay


def render(layout="routed.gds"):
    view = lay.LayoutView()
    view.load_layout(layout, 0)
    view.max_hier()
    view.set_config("grid-visible", "false")
    view.set_config("text-visible", "false")
    view.set_config("background-color", "#071322")
    view.set_config("drawing-workers", "1")
    view.clear_layers()

    def add(key, datatype, color):
        layer = lay.LayerProperties()
        layer.source = f"{key}/{datatype}@1"
        layer.frame_color = color
        layer.fill_color = color
        layer.dither_pattern = 0
        view.insert_layer(view.end_layers(), layer)

    # Local interconnect followed by metal 1 through 5.
    for key, color in enumerate((0x152944, 0x245572, 0x18A397, 0xF3C28B, 0xD9674A, 0x497EBE), 67):
        add(key, 20, color)
    view.zoom_box(db.DBox(0, 0, 400, 400))
    view.save_image("layout.png", 800, 800)
    # Overlay via cuts in the magnified view.
    for key, color in enumerate((0x72A9C5, 0xCDF7EE, 0xFFFAE0, 0xFFF3CD, 0xFFF3CD), 67):
        add(key, 44, color)
    view.zoom_box(db.DBox(235, 220, 279, 264))
    view.save_image("detail.png", 800, 800)


if __name__ == "__main__":
    render(*sys.argv[1:])
