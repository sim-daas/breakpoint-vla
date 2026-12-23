"""Realistic test-tube visuals (2026-12-23), drawn over the stock 16 x 100 mm cylinder, which stays as the hidden
collider: physics, mass and saved-action replays do not change. `SO101_TUBE_LOOK` picks one (default `plain` = the red
cylinder that every tube dataset and result up to 2026-12-22 was made with).

  blood   blood-collection tube: red ribbed cap, label, dark whole blood
  serum   the same tube after the centrifuge: gold cap, clot | gel | serum
  glass   open borosilicate tube with a rolled lip, claret reagent, no label

`SO101_TUBE_FILL="src:4;dst:0,3"` also stands other tubes of the same look in those rack holes (0-4 along the rack's +y).
They are visual only, so replays do not change, but nothing stops the arm from passing through them: pick holes that the
episode leaves clear (the carried tube passes only ~5 cm above the worktop).

Tube frame: origin at the centre, z up, +-50 mm. Glass radius 7.5 mm; the cap is 8.4 mm, 0.4 mm outside the collider.
Delete assets/generated/tube_*.usd to rebuild.
"""

import math
import os

import numpy as np

GEN = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "generated"))
LOOKS = ("blood", "serum", "glass")
R, WALL, BOT, TOP = 7.5, 1.0, -50.0, 50.0  # mm
RI = R - WALL
CAP_R, CAP_Z = 8.4, 33.0
LABEL_Z, LABEL_ARC = (-21.0, 25.0), (-130.0, 35.0)  # mm, deg about z (+x = across the rack, towards the front camera)


def arc(cr, cz, r, a0, a1, n=12):
    """Profile points (r, z) on a circle, angles in deg from +r."""
    a = np.radians(np.linspace(a0, a1, n))
    return [(cr + r * math.cos(t), cz + r * math.sin(t)) for t in a]


def lathe(strips, ribs=0, rib_h=0.0, n=96, span=(0.0, 360.0)):
    """Revolve profile strips [(r, z), ...] (mm) about z. Smooth within a strip, hard edge between strips. A strip going
    up has its normal outwards, going inwards has it up. Returns points (m), normals, uvs, quads."""
    P, N, UV, F, base = [], [], [], [], 0
    n = max(n, ribs * 8)
    th = np.radians(np.linspace(*span, n + 1))
    wave = 1.0 - rib_h * (0.5 - 0.5 * np.cos(ribs * th)) ** 2 if ribs else np.ones(n + 1)
    for k, prof in enumerate(strips):
        r, z = np.array(prof, float).T
        ribbed = wave if ribs and k == 0 else np.ones(n + 1)  # ribs on the first strip only
        rr = r[:, None] * ribbed
        p = np.stack([rr * np.cos(th), rr * np.sin(th), np.repeat(z[:, None], n + 1, 1)], -1)
        dth = np.gradient(p, axis=1)
        if abs(span[1] - span[0]) == 360:  # seam
            dth[:, 0] = dth[:, -1] = (p[:, 1] - p[:, -2]) / 2
        nrm = np.cross(dth, np.gradient(p, axis=0))
        for i in np.flatnonzero(r < 1e-6):  # on the axis the angle derivative vanishes
            j = 1 if i == 0 else i - 1
            nrm[i] = (0, 0, np.sign(nrm[j, :, 2].mean()))
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        m = len(r)
        u, v = np.meshgrid(np.linspace(0, 1, n + 1), (z - z.min()) / max(np.ptp(z), 1e-9))
        i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
        a = base + i * (n + 1) + j
        F.append(np.stack([a, a + 1, a + n + 2, a + n + 1], -1).reshape(-1, 4))
        P.append(p.reshape(-1, 3)), N.append(nrm.reshape(-1, 3)), UV.append(np.stack([u, v], -1).reshape(-1, 2))
        base += m * (n + 1)
    return np.concatenate(P) / 1000, np.concatenate(N), np.concatenate(UV), np.concatenate(F)


def glass_profile(lip):
    """Closed wall: outer bottom -> up -> rim -> inner wall down -> inner bottom."""
    out = arc(0, BOT + R, R, -90, 0, 20)
    if lip:  # rolled lip, 0.8 mm proud
        rim = [(R, TOP - 3.2)] + arc(R - 0.1, TOP - 1.1, 1.0, -70, 90, 14) + [(RI + 0.6, TOP - 0.15), (RI, TOP - 0.8)]
    else:
        rim = [(R, TOP - 2)] + arc(R - WALL / 2, TOP - 1.5, WALL / 2, 0, 180, 10)
    return [out + rim + arc(0, BOT + R, RI, 0, -90, 20)]


def fluid(z0, z1, r=R - 0.3, meniscus=0.9):
    """Solid of liquid between heights z0 (None = the round bottom) and z1. Opaque, and reaching into
    the glass wall: RealTimePathTracing drops a translucent body inside another one (checked with OmniGlass, OmniSurface
    and UsdPreviewSurface), and a real wall magnifies the liquid to almost the full width."""
    side = arc(0, BOT + R, r, -90, 0, 20) if z0 is None else [(r, z0)]
    top = [(r * s, z1 + meniscus * math.exp(-(1 - s) * r / 1.3)) for s in np.linspace(1, 0, 16)]
    strips = [side + [(r, z1 + meniscus)], top]
    return strips if z0 is None else [[(0, z0), (r, z0)]] + strips


def cap_profile():
    """Ribbed skirt, rounded shoulder, recessed top (stopper dimple)."""
    c, t = CAP_R, TOP
    return [
        [(c, CAP_Z + 1.0), (c, t - 3.5)],
        [(R + 0.05, CAP_Z), (c - 0.4, CAP_Z)] + arc(c - 0.4, CAP_Z + 0.4, 0.4, -90, 0, 6) + [(c, CAP_Z + 1.0)],
        [(c, t - 3.5)] + arc(c - 1.2, t - 1.2, 1.2, 0, 90, 10) + [(5.2, t)] + arc(5.2, t - 0.5, 0.5, 90, 180, 6),
        [(4.7, t - 0.5), (4.3, t - 2.2), (0, t - 2.2)],
    ]


def label_png(path, v=0):
    """Generic specimen label (invented data), text running along the tube: barcode, id line, fields, fill mark."""
    from PIL import Image, ImageDraw, ImageFont

    arc_mm = (R + 0.06) * math.radians(LABEL_ARC[1] - LABEL_ARC[0])
    s = 40  # px per mm
    w, h = int((LABEL_Z[1] - LABEL_Z[0]) * s), int(arc_mm * s)  # drawn lying down, then turned upright
    im = Image.new("RGB", (w, h), (238, 236, 229))
    d = ImageDraw.Draw(im)

    def font(mm, bold=False):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", int(mm * s))

    ink, rng = (28, 27, 30), np.random.default_rng(14 + v)
    d.rectangle([0, 0, 2.2 * s, h], fill=(150, 28, 38))
    for k, t in enumerate(("NAME", "DATE")):
        y = (1.6 + 3.1 * k) * s
        d.text((5 * s, y), t, font=font(1.7), fill=(95, 92, 96))
        d.line([11.5 * s, y + 2.1 * s, w - 9 * s, y + 2.1 * s], fill=(120, 118, 122), width=5)
    d.text((w - 7.2 * s, 1.6 * s), "8 mL", font=font(2.0, True), fill=ink)
    x = 5.0 * s
    while x < w - 4 * s:  # barcode
        b, g = rng.choice([1, 2, 3], 2) * 0.27 * s
        d.rectangle([x, 8.4 * s, x + b, 16.4 * s], fill=ink)
        x += b + g
    d.text((5 * s, 17.0 * s), ("S-0142  7731  06", "S-0139  7728  02", "S-0151  7740  11", "S-0147  7736  05")[v], font=font(2.5, True), fill=ink)
    im = Image.fromarray(np.clip(np.asarray(im) + rng.normal(0, 2.0, (h, w, 1)), 0, 255).astype(np.uint8))  # paper grain
    im.rotate(90, expand=True).save(path)


FILL_DZ, FILL_YAW, FILL_LEAN = (0.0, -6.0, 3.5, -10.0), (0.0, -25.0, 30.0, 8.0), 1.2  # mm, deg, deg; per variant


def usd_path(look, v=0):
    return os.path.join(GEN, f"tube_{look}{v or ''}.usd")


def build_tube_usd(look, v=0):
    """v = 0: the tube of the task. 1-3: the same look with another fill level and label, for the filler tubes."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    path, dz = usd_path(look, v), FILL_DZ[v]
    os.makedirs(GEN, exist_ok=True)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Tube").GetPrim())

    def pbr(name, color, rough, texture=None, **inputs):
        mat = UsdShade.Material.Define(stage, f"/Tube/mat/{name}")
        sh = UsdShade.Shader.Define(stage, f"/Tube/mat/{name}/shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        c = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        c.Set(Gf.Vec3f(*color))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        for k, v in inputs.items():
            sh.CreateInput(k, Sdf.ValueTypeNames.Float).Set(v)
        if texture:
            st = UsdShade.Shader.Define(stage, f"/Tube/mat/{name}/st")
            st.CreateIdAttr("UsdPrimvarReader_float2")
            st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
            tex = UsdShade.Shader.Define(stage, f"/Tube/mat/{name}/tex")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
            c.ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    def glass(name, color, ior):
        mat = UsdShade.Material.Define(stage, f"/Tube/mat/{name}")
        sh = UsdShade.Shader.Define(stage, f"/Tube/mat/{name}/shader")
        sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh.SetSourceAsset("OmniGlass.mdl", "mdl")
        sh.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        sh.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(ior)
        sh.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.0)
        for out in (mat.CreateSurfaceOutput("mdl"), mat.CreateVolumeOutput("mdl"), mat.CreateDisplacementOutput("mdl")):
            out.ConnectToSource(sh.ConnectableAPI(), "out")
        return mat

    def mesh(name, mat, *args, **kw):
        p, n, uv, f = lathe(*args, **kw)
        m = UsdGeom.Mesh.Define(stage, f"/Tube/{name}")
        m.CreateSubdivisionSchemeAttr("none")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)))
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype(np.float32)))
        m.SetNormalsInterpolation("vertex")
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.astype(np.int32).ravel()))
        m.CreateFaceVertexCountsAttr([4] * len(f))
        m.CreateExtentAttr([Gf.Vec3f(*map(float, p.min(0))), Gf.Vec3f(*map(float, p.max(0)))])
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
            Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

    mesh("glass", glass("glass", (0.97, 0.985, 0.98), 1.47), glass_profile(lip=look == "glass"))
    if look == "glass":
        mesh("liquid", pbr("claret", (0.42, 0.015, 0.07), 0.05), fluid(None, 14.0 + dz))
        stage.Save()
        return path
    if look == "blood":
        mesh("liquid", pbr("blood", (0.34, 0.012, 0.016), 0.12), fluid(None, 22.0 + dz))
        cap = (0.55, 0.02, 0.03)
    else:
        mesh("clot", pbr("clot", (0.26, 0.010, 0.014), 0.25), fluid(None, -9.0, meniscus=0.0))
        mesh("gel", pbr("gel", (0.62, 0.55, 0.42), 0.3), fluid(-8.95, -3.0, meniscus=0.4))
        mesh("liquid", pbr("serum", (0.72, 0.43, 0.09), 0.06), fluid(-2.95, 22.0 + dz))
        cap = (0.60, 0.40, 0.06)
    mesh("cap", pbr("cap", cap, 0.38), cap_profile(), ribs=36, rib_h=0.035)
    png = f"tube_label{v or ''}.png"
    label_png(os.path.join(GEN, png), v)
    mesh("label", pbr("label", (0.9, 0.9, 0.88), 0.55, texture=f"./{png}"),
         [[(R + 0.06, LABEL_Z[0]), (R + 0.06, LABEL_Z[1])]], span=LABEL_ARC)
    stage.Save()
    return path


def set_bounces(n=6):
    """The kit's 3 bounces turn glass dark grey and the liquid black; 6 is the renderer's own UI limit."""
    import carb

    carb.settings.get_settings().set("/rtx/rtpt/maxBounces", n)


def spawn_tube(prim_path, cfg, *args, **kwargs):
    """Stock cylinder spawn (body, collider, mass), then hide its mesh and add the look as visual-only children."""
    import isaaclab.sim.utils as su
    from isaaclab.sim.spawners.shapes import spawn_cylinder
    from pxr import UsdGeom

    look = os.environ["SO101_TUBE_LOOK"]
    assert look in LOOKS, f"SO101_TUBE_LOOK={look}: use plain or one of {LOOKS}"
    usd = usd_path(look)
    if not os.path.exists(usd):
        build_tube_usd(look)
    set_bounces()
    prim = spawn_cylinder(prim_path, cfg, *args, **kwargs)
    stage = su.get_current_stage()
    for p in su.find_matching_prim_paths(prim_path):
        mesh = UsdGeom.Imageable(stage.GetPrimAtPath(f"{p}/geometry/mesh"))
        mesh.MakeInvisible()  # not its parent: `geometry` is an untyped prim, so USD ignores visibility on it
        assert mesh.ComputeVisibility() == "invisible"
        UsdGeom.Xform.Define(stage, f"{p}/look").GetPrim().GetReferences().AddReference(usd)
    return prim


def spawn_rack(prim_path, cfg, *args, **kwargs):
    """Stock rack spawn, then the filler tubes of SO101_TUBE_FILL as visual-only children."""
    import isaaclab.sim.utils as su
    from isaaclab.sim.spawners.from_files import spawn_from_usd
    from pxr import Gf, UsdGeom

    from .tube_env_cfg import HOLES_Y

    prim = spawn_from_usd(prim_path, cfg, *args, **kwargs)
    fill = dict(q.split(":") for q in os.environ["SO101_TUBE_FILL"].split(";"))
    side, look = ("src" if "RackSrc" in prim_path else "dst"), os.environ["SO101_TUBE_LOOK"]
    stage = su.get_current_stage()
    for n, k in enumerate(int(h) for h in fill.get(side, "").split(",") if h):
        v = 1 + (n + (side == "src") * 2) % 3
        if not os.path.exists(usd_path(look, v)):
            build_tube_usd(look, v)
        for p in su.find_matching_prim_paths(prim_path):
            x = UsdGeom.Xform.Define(stage, f"{p}/filler{k}")  # leans about its foot, on the worktop
            x.AddTranslateOp().Set(Gf.Vec3d(0, HOLES_Y[k], 0))
            x.AddRotateXYZOp().Set(Gf.Vec3f(0, FILL_LEAN * (1 if k % 2 else -1), 0))
            x.AddRotateZOp(opSuffix="yaw").Set(FILL_YAW[v])
            x.AddTranslateOp(opSuffix="up").Set(Gf.Vec3d(0, 0, 0.0503))
            x.GetPrim().GetReferences().AddReference(usd_path(look, v))
    return prim


if __name__ == "__main__":  # geometry self-check, no Isaac needed
    for name, strips in (("glass", glass_profile(False)), ("lip", glass_profile(True)), ("fluid", fluid(None, 20.0)),
                         ("cap", cap_profile())):
        p, n, uv, f = lathe(strips)
        a, b, c, d = (p[f[:, i]] for i in range(4))
        fn = np.cross(c - a, d - b)
        ok = np.linalg.norm(fn, axis=1) > 1e-12
        agree = (fn[ok] * n[f[ok]].mean(1)).sum(1) > 0
        assert np.isfinite(n).all() and agree.all(), (name, agree.mean())
        assert abs(p[:, 2]).max() <= 0.05001, name
        vol = (np.einsum("ij,ij->i", a, np.cross(b, c)) + np.einsum("ij,ij->i", a, np.cross(c, d))).sum() / 6
        print(f"{name}: {len(p)} pts, winding ok, signed volume {vol * 1e6:.2f} mL")
