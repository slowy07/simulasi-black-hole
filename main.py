import math
import time
from dataclasses import dataclass, field

import matplotlib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.backend_bases import KeyEvent, MouseEvent
from matplotlib.patches import Circle

matplotlib.use("TkAgg")


class Konstanta:
    G: float = 1.0

    GRID_RANGE: int = 14
    GRID_LINES: int = 34
    GRID_POINTS: int = 90

    FPS: int = 16

    BH_MASS: float = 18.0

    DT_PLANET: float = 0.002
    DT_PROTON: float = 0.008

    MAX_TRAIL: int = 300


@dataclass
class ObjekMassa:
    posisi: np.ndarray
    velocity: np.ndarray
    massa: float
    radius_visual: float
    warna: str
    trail: list = field(default_factory=list)


@dataclass
class Kamera3D:
    azimuth: float = -35.0
    elevasi: float = 22.0
    jarak: float = 16.0
    offset_x: float = 0.0
    offset_y: float = 0.0

    def proyeksi(self, titik_3d: np.ndarray):
        if len(titik_3d) == 0:
            return np.array([]), np.array([])

        x, y, z = titik_3d[:, 0], titik_3d[:, 1], titik_3d[:, 2]
        az = math.radians(self.azimuth)
        el = math.radians(self.elevasi)
        cos_az, sin_az = math.cos(az), math.sin(az)
        cos_el, sin_el = math.cos(el), math.sin(el)

        x1 = x * cos_az - y * sin_az
        y1 = x * sin_az + y * cos_az
        y2 = y1 * sin_el + z * cos_el

        depth = self.jarak - y1 * cos_el + z * sin_el
        depth = np.clip(depth, 0.2, None)

        scale = self.jarak / depth

        sx = x1 * scale + self.offset_x
        sy = y2 * scale + self.offset_y

        return sx, sy


class EngineSpacetime:
    def __init__(self):
        self.objek_massa: list[ObjekMassa] = []

    def tambah_objek(self, obj: ObjekMassa):
        self.objek_massa.append(obj)

    def potential(self, x: float, y: float):
        z = 0.0
        for obj in self.objek_massa:
            dx = x - obj.posisi[0]
            dy = y - obj.posisi[1]
            r = math.sqrt(dx * dx + dy * dy + 0.35)
            z += -(Konstanta.G * obj.massa) / r
        return z

    def potential_batch(self, position: np.ndarray):
        z = np.zeros(len(position))
        for obj in self.objek_massa:
            dx = position[:, 0] - obj.posisi[0]
            dy = position[:, 1] - obj.posisi[1]
            r = np.sqrt(dx * dx + dy * dy + 0.35)
            z += -(Konstanta.G * obj.massa) / r
        return z

    def gravity_force(self, posisi: np.ndarray):
        total = np.zeros(2)
        for obj in self.objek_massa:
            direction = obj.posisi - posisi
            dist = np.linalg.norm(direction) + 0.15
            total += direction / dist * (Konstanta.G * obj.massa) / (dist**2)
        return total

    def gravity_force_3d(self, posisi_3d: np.ndarray):
        total = np.zeros(3)
        for obj in self.objek_massa:
            obj_pos = np.array([obj.posisi[0], obj.posisi[1], 0.0])
            direction = obj_pos - posisi_3d
            dist = np.linalg.norm(direction) * 0.15
            total += direction / dist * (Konstanta.G * obj.massa) / (dist**2)
        return total

    def generate_grid(self):
        range_grid = Konstanta.GRID_RANGE
        garis = Konstanta.GRID_LINES
        titik = Konstanta.GRID_POINTS
        vals = np.linspace(-range_grid, range_grid, garis)
        space = np.linspace(-range_grid, range_grid, titik)
        semua = []

        for c in vals:
            line = np.full((titik + 1, 3), np.nan)
            line[:-1, 0] = space
            line[:-1, 1] = c
            line[:-1, 2] = self.potential_batch(line[:-1, :2])
            semua.append(line)
        for c in vals:
            line = np.full((titik + 1, 3), np.nan)
            line[:-1, 0] = c
            line[:-1, 1] = space
            line[:-1, 2] = self.potential_batch(line[:-1, :2])
            semua.append(line)
        return np.vstack(semua)

    def total_energi(self):
        ke, pe = 0.0, 0.0
        for obj in self.objek_massa:
            ke += 0.5 * obj.massa * np.dot(obj.velocity, obj.velocity)
            for other in self.objek_massa:
                if other is obj:
                    continue
                r = np.linalg.norm(obj.posisi - other.posisi) + 0.15
                pe += -0.5 * Konstanta.G * obj.massa * other.massa / r
        return ke, pe, ke + pe


class Renderer:
    def __init__(self):
        self.kamera = Kamera3D()
        self.engine = EngineSpacetime()
        self.paused = False
        self.frame_count = 0
        self.riwayat_fps: list[float] = []
        self.waktu_sebelumnya = time.perf_counter()

        self.blackhole = ObjekMassa(
            posisi=np.array([0.0, 0.0]),
            velocity=np.array([0.0, 0.0]),
            massa=Konstanta.BH_MASS,
            radius_visual=40,
            warna="#000000",
        )
        self.engine.tambah_objek(self.blackhole)

        self.planets: list[ObjekMassa] = [
            ObjekMassa(
                posisi=np.array([8.0, 3.0]),
                velocity=np.array([0.02, -0.05]),
                massa=2.0,
                radius_visual=12,
                warna="#3b82f6",
            ),
            ObjekMassa(
                posisi=np.array([-6.0, 7.0]),
                velocity=np.array([0.05, 0.02]),
                massa=1.5,
                radius_visual=9,
                warna="#ef4444",
            ),
            ObjekMassa(
                posisi=np.array([0.0, -8.0]),
                velocity=np.array([0.04, 0.0]),
                massa=1.2,
                radius_visual=8,
                warna="#22c55e",
            ),
        ]
        for p in self.planets:
            self.engine.tambah_objek(p)

        # PROTON 3D - ditembak dari tepi
        self.proton_pos = np.zeros(3)
        self.proton_vel = np.zeros(3)
        self.proton_trail: list[np.ndarray] = []
        self.proton_hidup = False

        self.fig, self.ax = plt.subplots(figsize=(14, 9))
        self.fig.patch.set_facecolor("#050508")
        self.ax.set_facecolor("#050508")
        self.ax.set_xlim(-14, 14)
        self.ax.set_ylim(-9, 9)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

        self.grid_plot, = self.ax.plot([], [], color="#26263a", linewidth=0.6, alpha=0.45, zorder=1)

        self.bh_shadow = Circle((0, 0), 0, color="#000000", zorder=20)
        self.ax.add_patch(self.bh_shadow)
        self.eh_ring = Circle((0, 0), 0, fill=False, edgecolor="#ff3333", linewidth=1.5, alpha=0.5, zorder=21)
        self.ax.add_patch(self.eh_ring)
        self.bh_glow = Circle((0, 0), 0, color="#ff4444", alpha=0.08, zorder=16)
        self.ax.add_patch(self.bh_glow)

        self.planet_plots = []
        self.planet_trail_plots = []
        for p in self.planets:
            pl, = self.ax.plot([], [], marker="o", markersize=p.radius_visual, color=p.warna, zorder=15)
            self.planet_plots.append(pl)
            tl, = self.ax.plot([], [], linewidth=0.8, color=p.warna, alpha=0.25, zorder=8)
            self.planet_trail_plots.append(tl)

        self.proton_plot, = self.ax.plot([], [], marker="o", markersize=5, color="#00ffff", zorder=18)
        self.proton_trail_plot, = self.ax.plot([], [], linewidth=1.0, color="#00ffff", alpha=0.5, zorder=12)

        self.info_text = self.ax.text(-13.4, -8.3, "", color="#d4d4d8", fontsize=10, fontfamily="monospace", zorder=30)

        # INPUT
        self.drag = False
        self.mouse_button = None
        self.prev_x = 0
        self.prev_y = 0

        self.fig.canvas.mpl_connect("button_press_event", self.mouse_press)
        self.fig.canvas.mpl_connect("button_release_event", self.mouse_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self.mouse_move)
        self.fig.canvas.mpl_connect("scroll_event", self.scroll)
        self.fig.canvas.mpl_connect("key_press_event", self.key_press)

        # ANIMATION
        self.anim = animation.FuncAnimation(self.fig, self.loop, interval=Konstanta.FPS, blit=False)

    # INPUT HANDLERS
    def mouse_press(self, event: MouseEvent):
        if event.inaxes != self.ax:
            return
        self.drag = True
        self.mouse_button = event.button
        self.prev_x = event.xdata
        self.prev_y = event.ydata
        if event.button == 3 and not self.proton_hidup:
            self.tembak_proton(event.xdata, event.ydata)

    def mouse_release(self, event):
        self.drag = False

    def mouse_move(self, event):
        if not self.drag or event.inaxes != self.ax:
            return
        dx = event.xdata - self.prev_x
        dy = event.ydata - self.prev_y
        if self.mouse_button == 1:
            self.kamera.azimuth += dx * 4.0
            self.kamera.elevasi -= dy * 4.0
        elif self.mouse_button == 2:
            self.kamera.offset_x += dx
            self.kamera.offset_y += dy
        self.prev_x = event.xdata
        self.prev_y = event.ydata

    def scroll(self, event):
        if event.step > 0:
            self.kamera.jarak *= 0.9
        else:
            self.kamera.jarak *= 1.1
        self.kamera.jarak = np.clip(self.kamera.jarak, 4.0, 40.0)

    def key_press(self, event: KeyEvent):
        if event.key in ["q", "Q"]:
            plt.close(self.fig)
        elif event.key in ["r", "R"]:
            self.kamera = Kamera3D()
        elif event.key in ["f", "F"] and not self.proton_hidup:
            self.tembak_proton(0.0, 0.0)
        elif event.key == " ":
            self.paused = not self.paused
        elif event.key == "w" and self.proton_hidup:
            self.proton_vel[1] += 0.06
        elif event.key == "s" and self.proton_hidup:
            self.proton_vel[1] -= 0.06
        elif event.key == "a" and self.proton_hidup:
            self.proton_vel[0] -= 0.06
        elif event.key == "d" and self.proton_hidup:
            self.proton_vel[0] += 0.06
        elif event.key == "shift" and self.proton_hidup:
            self.proton_vel[2] += 0.04
        elif event.key == "control" and self.proton_hidup:
            self.proton_vel[2] -= 0.04



    def update_physics(self):
        for obj in self.engine.objek_massa:
            if obj is self.blackhole:
                continue
            if np.linalg.norm(obj.posisi - self.blackhole.posisi) < 1.5:
                continue
            force = self.engine.gravity_force(obj.posisi)
            obj.velocity += force * Konstanta.DT_PLANET
            obj.posisi += obj.velocity
            obj.trail.append(obj.posisi.copy())
            if len(obj.trail) > Konstanta.MAX_TRAIL:
                obj.trail.pop(0)

    def tembak_proton(self, target_x: float = 0.0, target_y: float = 0.0):
        start_x = -12.0
        start_y = np.clip(target_y, -7.0, 7.0)
        start_z = 0.0
        self.proton_pos = np.array([start_x, start_y, start_z])

        target = np.array([target_x, target_y, 0.0])
        arah = target - self.proton_pos
        an = np.linalg.norm(arah)
        if an > 0:
            arah = arah / an

        speed = 0.38
        self.proton_vel = arah * speed
        self.proton_trail = [self.proton_pos.copy()]
        self.proton_hidup = True

    def update_proton(self):
        if not self.proton_hidup:
            return

        force = self.engine.gravity_force_3d(self.proton_pos)
        self.proton_vel += force * Konstanta.DT_PROTON
        self.proton_pos += self.proton_vel
        self.proton_trail.append(self.proton_pos.copy())
        if len(self.proton_trail) > 220:
            self.proton_trail.pop(0)

        jarak_bh = np.linalg.norm(self.proton_pos[:2] - self.blackhole.posisi)
        if jarak_bh < 1.5:
            self.proton_hidup = False

        if np.linalg.norm(self.proton_pos) > 25:
            self.proton_hidup = False

    def render_grid(self):
        gx, gy = self.kamera.proyeksi(self.engine.generate_grid())
        self.grid_plot.set_data(gx, gy)

    def render_blackhole(self):
        bx, by = self.kamera.proyeksi(np.array([[0.0, 0.0, 0.0]]))
        cx, cy = bx[0], by[0]
        zoom = 16.0 / self.kamera.jarak
        self.bh_shadow.center = (cx, cy)
        self.bh_shadow.set_radius(2.0 * zoom)
        self.eh_ring.center = (cx, cy)
        self.eh_ring.set_radius(1.8 * zoom)
        self.eh_ring.set_alpha(0.3 + 0.3 * math.sin(self.frame_count * 0.03))
        self.bh_glow.center = (cx, cy)
        self.bh_glow.set_radius(6.0 * zoom)

    def render_planets(self):
        for i, planet in enumerate(self.planets):
            pz = self.engine.potential(planet.posisi[0], planet.posisi[1])
            px, py = self.kamera.proyeksi(np.array([[planet.posisi[0], planet.posisi[1], pz]]))
            self.planet_plots[i].set_data([px[0]], [py[0]])
            if len(planet.trail) > 2:
                tn = np.array(planet.trail)
                zv = self.engine.potential_batch(tn)
                tx, ty = self.kamera.proyeksi(np.column_stack([tn[:, 0], tn[:, 1], zv]))
                self.planet_trail_plots[i].set_data(tx, ty)

    def render_proton(self):
        px, py = self.kamera.proyeksi(np.array([self.proton_pos]))
        self.proton_plot.set_data([px[0]], [py[0]])
        if len(self.proton_trail) > 2:
            tx, ty = self.kamera.proyeksi(np.array(self.proton_trail))
            self.proton_trail_plot.set_data(tx, ty)

    def render_hud(self):
        rata_fps = np.mean(self.riwayat_fps) if self.riwayat_fps else 0
        ke, pe, te = self.engine.total_energi()
        status = "HIDUP" if self.proton_hidup else "MATI"
        teks = (
            f"Az:{self.kamera.azimuth:.0f} El:{self.kamera.elevasi:.0f} Z:{self.kamera.jarak:.1f}\n"
            f"FPS:{rata_fps:.0f} Planet:{len(self.planets)}\n"
            f"Proton {status} ({self.proton_pos[0]:.1f},{self.proton_pos[1]:.1f},{self.proton_pos[2]:.1f})\n"
            f"KE:{ke:+.1f} PE:{pe:+.1f} TE:{te:+.1f}\n"
        )
        if self.paused:
            teks += "\nPAUSED\n"
        self.info_text.set_text(teks)

    def loop(self, frame):
        if not self.paused:
            self.frame_count += 1
            self.update_physics()
            self.update_proton()

        self.render_grid()
        self.render_blackhole()
        self.render_planets()
        self.render_proton()
        self.render_hud()

        now = time.perf_counter()
        dt = now - self.waktu_sebelumnya
        self.waktu_sebelumnya = now
        if dt > 0:
            self.riwayat_fps.append(1.0 / dt)
            if len(self.riwayat_fps) > 30:
                self.riwayat_fps.pop(0)

        return [
            self.grid_plot, self.bh_shadow, self.eh_ring, self.bh_glow,
            self.proton_plot, self.proton_trail_plot, self.info_text,
            *self.planet_plots, *self.planet_trail_plots,
        ]

    def run(self):
        nama = ["Biru", "Merah", "Hijau"]
        print(f"massa blackhole: {Konstanta.BH_MASS}")
        for i, p in enumerate(self.planets):
            jarak = np.linalg.norm(p.posisi)
            print(f"Planet {nama[i]}")
            print(f"  Jarak ke BH : {jarak:.1f} unit")
            rasio = p.massa / Konstanta.BH_MASS * 100
            print(f"rasio: {rasio}")
            print()
        plt.show()


if __name__ == "__main__":
    app = Renderer()
    app.run()
