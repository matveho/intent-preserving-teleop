"""Display trial controls, shared-policy settings and two alignment views."""

import multiprocessing
import queue
import subprocess
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import mujoco
import numpy as np

from .curriculum import PROFILES
from .task_state import task_metrics

BLENDING_MODES = {"Fixed": "fixed", "Proximity": "proximity", "Full": "full", "Guided": "guided"}
VECTOR_COLORS = {"Human": (0.0, 0.85, 1.0, 1.0), "Policy": (1.0, 0.15, 0.75, 1.0),
                 "Blended": (1.0, 0.70, 0.0, 1.0)}
VECTOR_SCALE = 1.0  # 0.1 m/s draws a 10 cm arrow


# draw command velocities from the peg tip
def motion_vectors(scene, origin, vectors):
    scene.ngeom = 0
    if vectors is None:
        return
    for velocity, color in zip(vectors, VECTOR_COLORS.values()):
        velocity = np.asarray(velocity)
        length = VECTOR_SCALE * np.linalg.norm(velocity)
        if not np.isfinite(length) or length < 1e-6:
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), origin, np.eye(3).ravel(), color)
        geom.rgba[3] = 0.99  # keep arrows visible through the peg
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, min(0.001, length * 0.06),
                             origin, origin + VECTOR_SCALE * velocity)
        scene.ngeom += 1

DISPLAY_MODEL_ARRAYS = (
    "body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia",
    "body_subtreemass", "body_bvhadr", "body_bvhnum", "geom_pos", "geom_quat",
    "geom_size", "geom_rbound", "geom_aabb", "geom_rgba", "geom_friction",
    "bvh_aabb", "bvh_child", "bvh_depth", "bvh_nodeid", "site_pos", "site_quat",
    "site_size", "light_pos", "light_diffuse",
)


# position the main camera around the target
def camera_view(viewer, env, name):
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = env.data.site_xpos[env.hole_entry_site_id] + [0, 0, 0.04]
    if name in ("alignment", "diagonal", "front"):
        viewer.cam.lookat[:] = env.data.site_xpos[env.hole_entry_site_id]
    axis = env.data.site_xmat[env.hole_entry_site_id].reshape(3, 3)[:, 2]
    heading = np.degrees(np.arctan2(axis[1], axis[0])) + 180
    settings = {"overview": (135, -25, 1.25), "alignment": (heading, -5, 0.45),
                "diagonal": (heading - 35, -35, 0.65), "side": (90, -15, 0.60),
                "front": (heading + 80, -5, 0.60)}
    if name == "wrist":
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    else:
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = settings[name]


class DisplayProcess:
    """Render copies of simulator state without locking or delaying robot control."""

    # start rendering in a separate process
    def __init__(self, events, camera="diagonal", haptics=False):
        context = multiprocessing.get_context("spawn")
        self.frames = context.Queue(maxsize=1)
        self.stop = context.Event()
        self.health = context.Array("d", [time.monotonic(), 0, 0], lock=False)
        self.process = context.Process(
            target=_display_worker,
            args=(self.frames, events, self.stop, self.health, haptics),
            name="phantom-display",
        )
        self.camera, self.camera_serial = camera, 0
        self.last_update = 0.0
        self.scene = None
        self.process.start()

    # copy model changes for the trial reset
    def reset(self, env, camera):
        self.camera, self.camera_serial = camera, self.camera_serial + 1
        # send changed body bounds
        body_bvh_count = int(np.max(env.model.body_bvhadr + env.model.body_bvhnum))
        self.scene = dict(
            xml=env.xml_str,
            topology=(
                env.model.nq, env.model.nv, env.model.na, env.model.nu,
                env.model.nbody, env.model.ngeom, env.model.nsite, env.model.names,
                mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_INTEGRATION),
            ),
            model_arrays={
                name: getattr(env.model, name)[
                    :body_bvh_count if name.startswith("bvh_") else None
                ].copy()
                for name in DISPLAY_MODEL_ARRAYS
            },
            attributes={
                name: getattr(env, name)
                for name in ("active_hole", "hole_entry_site_id", "peg_tip_site_id", "peg_geom_id", "_holes")
            },
            generation=self.camera_serial,
        )

    # request a camera change
    def select_camera(self, name):
        self.camera, self.camera_serial = name, self.camera_serial + 1

    # read desktop lock state from the display process
    @property
    def locked(self):
        return bool(self.health[1])

    # detect missing display heartbeats
    @property
    def stalled(self):
        return not self.health[2] or time.monotonic() - self.health[0] > 2.0

    # check that the display process is alive
    def is_running(self):
        return self.process.is_alive()

    # send a display snapshot without blocking control
    def publish(self, env, observation, session, vectors=None, **controls):
        now = time.monotonic()
        if now - self.last_update < 0.05:
            return
        self.last_update = now
        state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(env.model, state_type))
        mujoco.mj_getState(env.model, env.data, state, state_type)
        summary = SimpleNamespace(
            **{name: getattr(session, name) for name in (
                "outcome", "outcome_detail", "phase", "message", "progress", "remaining_s",
            )}, writer=bool(session.writer),
        )
        try:
            self.frames.put_nowait(dict(
                scene=self.scene, state=state, observation=observation, session=summary,
                controls=controls, vectors=vectors, camera=(self.camera_serial, self.camera),
            ))
        except queue.Full:
            pass  # drop display frames only

    # stop the display process and release its queue
    def close(self):
        self.stop.set()
        self.process.join(timeout=3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        self.frames.cancel_join_thread()
        self.frames.close()


# join graphics threads before replacing the model
def _close_viewer(viewer, threads):
    if viewer:
        viewer.close()
    for thread in threads:
        thread.join(timeout=2)
        if thread.is_alive():
            raise RuntimeError("Display thread did not stop; refusing to recreate graphics windows.")


# update windows from simulator snapshots
def _display_worker(frames, events, stop, health, haptics):
    import ctypes
    import sys

    if sys.platform.startswith("linux"):
        if not ctypes.CDLL("libX11.so.6").XInitThreads():
            raise RuntimeError("Could not initialize X11 thread support.")
    import mujoco.viewer

    desktop = DesktopSession()
    viewer = panel = views = env = None
    viewer_threads = []
    generation = camera_serial = None
    packet = None
    try:
        while not stop.is_set():
            started = time.monotonic()
            health[0], health[1] = started, desktop.is_locked()
            try:
                packet = frames.get(timeout=0.02)
            except queue.Empty:
                pass
            if packet is None:
                continue
            scene = packet["scene"]
            if viewer and not viewer.is_running():
                break
            if generation != scene["generation"]:
                # rebuild graphics only when the model topology changes
                if env is None or env.topology != scene["topology"]:
                    _close_viewer(viewer, viewer_threads)
                    viewer, viewer_threads = None, []
                    if views:
                        views.close()
                    model = mujoco.MjModel.from_xml_string(scene["xml"])
                    env = SimpleNamespace(
                        model=model, data=mujoco.MjData(model), topology=scene["topology"],
                    )
                    views = None
            with viewer.lock() if viewer else nullcontext():
                if generation != scene["generation"]:
                    for name, values in scene["model_arrays"].items():
                        getattr(env.model, name)[:len(values)] = values
                    env.__dict__.update(scene["attributes"])
                    generation = scene["generation"]
                mujoco.mj_setState(env.model, env.data, packet["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
                mujoco.mj_forward(env.model, env.data)
                if viewer and camera_serial != packet["camera"][0]:
                    camera_serial, name = packet["camera"]
                    camera_view(viewer, env, name)
            controls = packet["controls"]
            if panel is None:
                panel = OperatorPanel(
                    events, packet["session"], haptics, controls["profile"],
                    controls["wall_position"],
                    shared=controls.get("shared"),
                    workspace=controls.get("workspace"),
                    evaluation=controls.get("evaluation", False),
                )
            if views is None:
                views = AlignmentViews(env, panel.window)
            if viewer is None:
                # create alignment views before the main viewer
                previous_threads = set(threading.enumerate())
                viewer = mujoco.viewer.launch_passive(
                    env.model, env.data, key_callback=events.put,
                    show_left_ui=False, show_right_ui=False,
                )
                viewer_threads = [
                    thread for thread in set(threading.enumerate()) - previous_threads
                    if thread.name != "QueueFeederThread"
                ]
                with viewer.lock():
                    camera_serial, name = packet["camera"]
                    camera_view(viewer, env, name)
                foreground_viewer()
            if not health[1]:
                with viewer.lock():
                    motion_vectors(viewer.user_scn, env.data.site_xpos[env.peg_tip_site_id], packet["vectors"])
                views.update(packet["session"])
                panel.update(packet["observation"], packet["session"], **controls)
                viewer.sync()
            else:
                panel.window.update()
            health[2] = 1
            time.sleep(max(0, 1 / 30 - (time.monotonic() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        health[2] = 0
        events.put("quit")
        _close_viewer(viewer, viewer_threads)
        if views:
            views.close()
        if panel:
            panel.close()
        desktop.close()


class DesktopSession:
    """Keep PHANToM sessions awake and detect an explicit desktop lock."""

    # prevent idle sleep during collection
    def __init__(self):
        self.manager = self.screen = self.cookie = None
        self.checked_at, self.locked = 0.0, False
        try:
            import dbus
        except ImportError:
            return
        self.error_type = dbus.DBusException
        try:
            bus = dbus.SessionBus()
            self.screen = dbus.Interface(
                bus.get_object("org.gnome.ScreenSaver", "/org/gnome/ScreenSaver"),
                "org.gnome.ScreenSaver",
            )
            self.manager = dbus.Interface(
                bus.get_object("org.gnome.SessionManager", "/org/gnome/SessionManager"),
                "org.gnome.SessionManager",
            )
            self.cookie = self.manager.Inhibit(
                "PHANToM collection", 0, "Collecting teleoperation demonstrations", 8
            )
        except dbus.DBusException:
            pass  # desktop integration is optional

    # poll the desktop lock state
    def is_locked(self):
        now = time.monotonic()
        if self.screen is not None and now - self.checked_at >= 0.25:
            self.checked_at = now
            try:
                self.locked = bool(self.screen.GetActive(timeout=0.05))
            except self.error_type:
                self.screen = None
                self.locked = False
        return self.locked

    # restore normal idle behaviour
    def close(self):
        if self.cookie is not None:
            try:
                self.manager.Uninhibit(self.cookie)
            except self.error_type:
                pass  # session may already be closed


# raise the project windows
def foreground_viewer():
    """
    Ask the desktop to activate MuJoCo once, without grabbing focus repeatedly.
    """
    try:
        from Xlib import X, display, protocol

        connection = display.Display()
        root = connection.screen().root
        clients = root.get_full_property(
            connection.intern_atom("_NET_CLIENT_LIST"), X.AnyPropertyType
        )
        for wid in [] if clients is None else clients.value:
            window = connection.create_resource_object("window", int(wid))
            title = window.get_full_property(connection.intern_atom("_NET_WM_NAME"), X.AnyPropertyType)
            name = title.value.decode(errors="replace") if title else window.get_wm_name() or ""
            if "mujoco" not in name.lower() and not name.startswith("PHANToM - ") and name != "Project PHANTOM":
                continue
            window.configure(stack_mode=X.Above)
            root.send_event(
                protocol.event.ClientMessage(
                    window=window,
                    client_type=connection.intern_atom("_NET_ACTIVE_WINDOW"),
                    data=(32, [2, X.CurrentTime, 0, 0, 0]),
                ),
                event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask,
            )
        connection.sync()
        connection.close()
    except (ImportError, OSError):
        pass  # focus control requires x11


STATUS = {
    "ready": ("READY", "#45556b"),
    "running": ("RUNNING", "#175caa"),
    "recording": ("RECORDING", "#175caa"),
    "success": ("SUCCESS", "#08783e"),
    "failure": ("FAILED", "#b51f2b"),
    "invalid": ("INVALID DATA", "#b51f2b"),
    "blocked": ("NOT RECORDING", "#b51f2b"),
    "discarded": ("DISCARDED", "#7b3442"),
    "stopped": ("STOPPED", "#745719"),
}
# outcome to banner text and colour
def result_style(session):
    return STATUS[session.outcome]


class OperatorPanel:
    # build training testing and control tabs
    def __init__(self, events, session, haptics=False, profile="varied", wall_position="right",
                 shared=None, workspace="test", evaluation=False):
        import tkinter as tk
        from tkinter import ttk

        self.events, self.workspace, self.recording = events, workspace, False
        self.evaluation, self.last_rating_prompt = evaluation, None
        self.window = tk.Tk()
        self.window.title("Project PHANTOM")
        self.window.geometry("460x780+20+50")
        self.window.minsize(440, 720)
        self.window.attributes("-topmost", True)
        self.window.protocol("WM_DELETE_WINDOW", lambda: events.put("quit"))
        self.last_update = 0
        self.last_cue, self.cue_time = None, 0.0
        style = ttk.Style(self.window)
        style.theme_use("clam")
        style.configure(".", font=("Sans", 10))
        style.configure("TFrame", background="#f4f6f9")
        style.configure("TLabel", background="#f4f6f9", foreground="#263445")
        style.configure("TNotebook.Tab", padding=(12, 7))
        style.configure("TButton", padding=(8, 8))
        style.configure("Start.TButton", font=("Sans", 12, "bold"), background="#175caa", foreground="white")
        panel = ttk.Frame(self.window, padding=12)
        panel.pack(fill="both", expand=True)
        self.banner = tk.Label(panel, text="READY", font=("Sans", 32, "bold"), fg="white", bg="#45556b", pady=10)
        self.banner.pack(fill="x", pady=8)
        self.state, self.metrics, self.progress, self.error = [tk.StringVar() for _ in range(4)]
        ttk.Label(panel, textvariable=self.state, font=("Sans", 11, "bold")).pack(anchor="w", pady=4)
        footer = ttk.Frame(panel)
        footer.pack(side="bottom", fill="x")
        ttk.Label(footer, textvariable=self.progress).pack(anchor="w", pady=4)
        ttk.Label(footer, textvariable=self.error, foreground="#a32020", wraplength=420).pack(anchor="w")
        self.tabs = ttk.Notebook(panel)
        self.tabs.pack(fill="both", expand=True)
        training, controls = [ttk.Frame(self.tabs, padding=8) for _ in range(2)]
        self.tabs.add(training, text="Training")
        self.workspaces = {"train": training}
        self.assistance = tk.BooleanVar(value=bool(shared and shared["enabled"]))
        self.assistance_weight = tk.DoubleVar(value=shared["weight"] if shared else 0.3)
        self.assistance_status = tk.StringVar()
        self.blending = tk.StringVar(value="Fixed")
        self.last_blending = None
        self.blending_modes = BLENDING_MODES
        testing = ttk.Frame(self.tabs, padding=8)
        self.workspaces["test"] = testing
        self.tabs.add(testing, text="Testing")
        if evaluation:
            self.tabs.tab(training, state="hidden")
        self.tabs.select(self.workspaces[workspace])
        self.assist_control = ttk.Checkbutton(testing, text="Assist [0]", variable=self.assistance,
            command=lambda: events.put(("assistance", self.assistance.get())))
        self.assist_control.pack(anchor="w")
        options = ttk.Frame(testing)
        options.pack(fill="x", pady=5)
        options.columnconfigure(1, weight=1)
        self.blending_selector = self.selector(options, "Blending", self.blending, tuple(self.blending_modes),
                      "blending", 0, self.blending_modes)
        weight = ttk.Frame(testing)
        weight.pack(fill="x")
        self.assistance_scale = tk.Scale(weight, from_=0, to=1, resolution=0.01,
            variable=self.assistance_weight, orient="horizontal", label="Weight",
            command=lambda value: events.put(("assistance_weight", float(value))), highlightthickness=0)
        self.assistance_scale.pack(fill="x")
        self.full_controls = ttk.Frame(weight)
        self.full_controls.columnconfigure(1, weight=1)
        self.full_weights = {}
        for row, name in enumerate(("confidence", "agreement", "proximity")):
            variable = self.full_weights[name] = tk.DoubleVar(value=(shared or {}).get("full_weights", {}).get(name, 1.0))
            ttk.Label(self.full_controls, text=name.capitalize()).grid(row=row, column=0, sticky="w")
            tk.Scale(self.full_controls, from_=0, to=1, resolution=0.05, orient="horizontal",
                     variable=variable, highlightthickness=0, showvalue=False, width=12,
                     command=lambda value, n=name: events.put(("full_" + n, float(value)))).grid(
                         row=row, column=1, sticky="ew")
            ttk.Label(self.full_controls, textvariable=variable, width=4).grid(row=row, column=2)
        ttk.Label(self.full_controls, text="0 ignores a factor · 1 applies it fully").grid(
            row=3, column=0, columnspan=3, sticky="w", pady=3)
        self.full_status = tk.StringVar(value="\n" * 6)
        ttk.Label(self.full_controls, textvariable=self.full_status, font=("Monospace", 9)).grid(
            row=4, column=0, columnspan=3, sticky="w")
        self.assistance_status_label = ttk.Label(testing, textvariable=self.assistance_status)
        self.assistance_status_label.pack(anchor="w", pady=5)
        if evaluation:
            self.assist_control.pack_forget()
            options.pack_forget()
            weight.pack_forget()
            self.assistance_status_label.pack_forget()
        self.tabs.add(controls, text="Controls")
        self.alignments = []
        for page in self.workspaces.values():
            instrument = ttk.Frame(page)
            instrument.pack(fill="x", pady=5)
            canvas = tk.Canvas(instrument, width=130, height=130, bg="#f5f7fa", highlightthickness=0)
            canvas.pack(side="left", padx=(0, 12))
            self.alignments.append(canvas)
            ttk.Label(instrument, textvariable=self.metrics, font=("Monospace", 10)).pack(side="left")
        selectors = ttk.Frame(training)
        selectors.pack(fill="x", pady=4)
        selectors.columnconfigure(1, weight=1)
        self.phase = tk.StringVar(value=session.phase)
        self.profile = tk.StringVar(value=profile)
        self.wall_position = tk.StringVar(value=wall_position)
        self.phase_select = self.selector(selectors, "Mode", self.phase,
            ("practice", "demonstration"), "phase", 0)
        self.profile_select = self.selector(selectors, "Difficulty", self.profile, PROFILES, "profile", 1)
        self.wall_select = self.selector(selectors, "Wall", self.wall_position,
            ("right", "left", "back"), "wall_position", 2)
        for name, page in self.workspaces.items():
            continuous = name == "test" and not evaluation
            self.button(page, "Start [N]", 78, "Start.TButton")
            actions = ttk.Frame(page)
            actions.pack(fill="x", pady=3)
            for label, code in ((("Clear result [R]", 82),) if continuous else (("Retry [R]", 82), ("Discard [X]", 88))):
                ttk.Button(actions, text=label, command=lambda c=code: events.put(c)).pack(
                    side="left", expand=True, fill="x", padx=2)
            self.button(page, "Stop [S]", 83)
        self.reposition, self.precision, self.auto, self.feedback = [tk.StringVar() for _ in range(4)]
        for variable, code in ((self.reposition, 32), (self.precision, 80), (self.auto, 65), (self.feedback, 72)):
            button = ttk.Button(controls, textvariable=variable, command=lambda c=code: events.put(c))
            button.pack(fill="x", pady=3)
            if code == 72 and not haptics:
                button.state(["disabled"])
        self.feedback_force = tk.DoubleVar(value=0.8)
        self.force_scale = tk.Scale(controls, from_=0, to=0.8, resolution=0.05,
            orient="horizontal", label="Force (N)", variable=self.feedback_force, highlightthickness=0,
            command=lambda value: events.put(("feedback_force", float(value))),
            state="normal" if haptics else "disabled")
        self.force_scale.pack(fill="x", pady=(0, 12))
        self.show_vectors = tk.BooleanVar(value=not evaluation)
        ttk.Checkbutton(controls, text="Show vectors", variable=self.show_vectors,
                        state="disabled" if evaluation else "normal",
                        command=lambda: events.put(("show_vectors", self.show_vectors.get()))).pack(anchor="w")
        legend = ttk.Frame(controls)
        legend.pack(fill="x", pady=4)
        for name, color in VECTOR_COLORS.items():
            hex_color = "#" + "".join(f"{int(channel * 180):02x}" for channel in color[:3])
            ttk.Label(legend, text=name, foreground=hex_color).pack(side="left", padx=(0, 16))
        ttk.Label(controls, text=f"0.1 m/s = {VECTOR_SCALE * 10:g} cm").pack(anchor="w", pady=(0, 8))
        cameras = ttk.Frame(controls)
        cameras.pack(fill="x")
        for i, (label, code) in enumerate((("Overview [F1]", 290), ("Alignment [F2]", 291),
                                          ("Diagonal [F3]", 292), ("Depth [F4]", 293))):
            ttk.Button(cameras, text=label, command=lambda c=code: events.put(c)).grid(
                row=i // 2, column=i % 2, padx=3, pady=3, sticky="ew")
        self.base_position = tk.StringVar()
        ttk.Label(controls, textvariable=self.base_position, font=("Monospace", 9)).pack(anchor="w", pady=8)
        for key in "nrsxaphbNRSXAPHB01234":
            self.window.bind("<KeyPress-" + key + ">", lambda event, c=ord(key.upper()): self.key(event, c))
        for number in range(1, 7):
            self.window.bind(f"<F{number}>", lambda event, c=289 + number: self.key(event, c))
        self.window.bind("<KeyPress-space>", lambda event: self.key(event, 32))
        self.tabs.bind("<<NotebookTabChanged>>", self.select_workspace)
        self.window.update()

    # switch modes between trials
    def select_workspace(self, event):
        for name, page in self.workspaces.items():
            if self.tabs.select() == str(page) and name != self.workspace:
                if self.recording:
                    self.tabs.select(self.workspaces[self.workspace])
                else:
                    self.events.put(("workspace", name))

    # route shortcuts outside text inputs
    def key(self, event, code):
        kind = event.widget.winfo_class()
        if kind not in ("Entry", "TEntry") and not (kind == "TCombobox" and code == 32):
            self.events.put(code)

    # dropdown selection to control event
    def selector(self, parent, label, variable, values, event, row, mapping=None):
        from tkinter import ttk
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
        combo = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly", width=20)
        combo.grid(row=row, column=1, sticky="ew", pady=2)
        combo.bind("<<ComboboxSelected>>", lambda e: self.events.put(
            (event, mapping[variable.get()] if mapping else variable.get())))
        return combo

    # button click to control event
    def button(self, parent, label, code, style="TButton"):
        from tkinter import ttk
        button = ttk.Button(parent, text=label, style=style, command=lambda: self.events.put(code))
        button.pack(fill="x", pady=3)
        return button

    # refresh controls and alignment indicators at 10 hz
    def update(self, obs, session, precision, seed, reposition=False, feedback=False,
               auto_precision=True, profile="varied",
               wall_position="right", shared=None, workspace="test", evaluation=False,
               evaluation_prompt=None, evaluation_complete=False, show_vectors=True):
        now = time.monotonic()
        if now - self.last_update < 0.1:
            return
        self.last_update = now
        m = task_metrics(obs)
        self.metrics.set(f"Offset X {m['offset_x_m'] * 1000:+6.1f} mm\n"
                         f"Offset Y {m['offset_y_m'] * 1000:+6.1f} mm\n"
                         f"Tilt     {np.degrees(m['tilt_error_rad']):6.1f} deg\n"
                         f"Depth    {m['insertion_depth_m'] * 1000:6.1f} mm\n"
                         f"Force    {m['force_n']:6.1f} N")
        self.base_position.set(f"Base [m]  X {obs.ee_pos[0]:+.3f}  Y {obs.ee_pos[1]:+.3f}  Z {obs.ee_pos[2]:+.3f}")
        title, color = result_style(session)
        self.banner.configure(text=title, bg=color)
        if shared and shared["enabled"] and shared["blending"] == "guided":
            cue = (session.outcome if session.outcome in ("success", "failure") else
                   "aligned" if (session.writer or session.outcome == "running") and shared.get("alignment_ready") else None)
            if cue and cue != self.last_cue and (cue != "aligned" or now - self.cue_time > 2):
                sound = {"aligned": "message", "success": "complete", "failure": "dialog-warning"}[cue]
                try:
                    subprocess.Popen(["canberra-gtk-play", "-i", sound],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except FileNotFoundError:
                    self.window.bell()
                self.cue_time = now
            self.last_cue = cue
        self.recording = bool(session.writer)
        if evaluation:
            self.state.set("Evaluation complete — close the app to finish" if evaluation_complete else
                           f"{session.remaining_s:04.1f} s" if self.recording else "Ready — press Start")
        else:
            self.state.set((f"{session.remaining_s:04.1f} s  |  " if self.recording else "") + f"Seed {seed}")
        self.error.set(session.message if session.outcome in ("blocked", "invalid") else
                       session.outcome_detail.split(". ")[0] if session.outcome == "failure" else "")
        if evaluation and evaluation_prompt and evaluation_prompt != self.last_rating_prompt:
            self.last_rating_prompt = evaluation_prompt
            self._ask_ease_rating(evaluation_prompt)
        if workspace != self.workspace:
            self.workspace = workspace
            self.tabs.select(self.workspaces[workspace])
        for name, page in self.workspaces.items():
            if evaluation and name == "train":
                continue
            self.tabs.tab(page, state="disabled" if self.recording and name != workspace else "normal")
        x, y = np.clip(np.array([-m["offset_y_m"], -m["offset_x_m"]]) * 2500, -52, 52) + 65
        aligned = m["lateral_error_m"] < 0.003 and m["tilt_error_rad"] < 0.12
        for canvas in self.alignments:
            canvas.delete("all")
            canvas.create_line(10, 65, 120, 65, fill="#aab5c2")
            canvas.create_line(65, 10, 65, 120, fill="#aab5c2")
            canvas.create_oval(57, 57, 73, 73, outline="#34945a", width=2)
            canvas.create_oval(x-5, y-5, x+5, y+5, fill="#26854c" if aligned else "#ce761a", outline="")
        self.reposition.set("Resume" if reposition else "Hold")
        self.precision.set(f"Precision: {'ON' if precision else 'OFF'}")
        self.auto.set(f"Auto precision: {'ON' if auto_precision else 'OFF'}")
        self.feedback.set(f"Feedback: {'ON' if feedback else 'OFF'}")
        self.show_vectors.set(show_vectors)
        self.phase.set(session.phase)
        self.profile.set(profile)
        self.wall_position.set(wall_position)
        for combo in (self.phase_select, self.profile_select, self.wall_select):
            combo.configure(state="disabled" if self.recording or shared is not None else "readonly")
        if shared is not None:
            self.assistance.set(shared["enabled"])
            if shared["blending"] != self.last_blending:
                self.last_blending = shared["blending"]
                self.blending.set(next(k for k, v in self.blending_modes.items() if v == self.last_blending))
                self.assistance_scale.pack_forget()
                self.full_controls.pack_forget()
                if self.last_blending == "fixed":
                    self.assistance_scale.pack(fill="x")
                elif self.last_blending == "full":
                    self.full_controls.pack(fill="x")
                self.window.update_idletasks()
                height = min(self.window.winfo_screenheight() - 80, self.window.winfo_reqheight())
                if height > self.window.winfo_height():
                    self.window.geometry(f"{self.window.winfo_width()}x{height}")
            scores, factors = shared.get("scores", {}), shared.get("factors", {})
            if self.last_blending == "full":
                if scores and factors:
                    self.full_status.set("Score           Raw  Applied\n" + "\n".join(
                        f"{name.capitalize():11s} {scores[name]:5.0%} {factors[name]:7.0%}" for name in self.full_weights)
                        + f"\nSpread xyz/rot  {shared['translation_disagreement']:.2f} / {shared['rotation_disagreement']:.2f}"
                        + f"\nUncertainty {shared['uncertainty']:.2f}  Distance {shared['distance_m'] * 100:.1f} cm"
                        + f"\nInference {shared['inference_ms']:.0f} ms · {shared['reason']}")
                else:
                    self.full_status.set(shared["reason"] + "\n" * 6)
            self.assistance_status.set(shared["reason"] if shared["blending"] == "guided" else
                                       f"Weight: {shared['alpha']:.0%} applied / {shared['target_weight']:.0%} requested")
        self.progress.set(f"Demonstrations: {session.progress.get('successes', 0)}" if shared is None else "")
        self.window.update()

    # ask the operator for a short ease-of-use rating after a recorded attempt
    def _ask_ease_rating(self, episode_id):
        import tkinter as tk
        from tkinter import ttk

        dialog = tk.Toplevel(self.window)
        dialog.title("Trial feedback")
        dialog.transient(self.window)
        dialog.geometry("620x250")
        ttk.Label(dialog, text="How easy was that attempt?", font=("Sans", 12, "bold")).pack(pady=(16, 4))
        rating = tk.IntVar(value=0)
        choices = ttk.Frame(dialog)
        choices.pack(fill="x", padx=12, pady=12)
        labels = ("1\nVery difficult", "2\nDifficult", "3\nNeutral", "4\nEasy", "5\nVery easy")
        for value, label in enumerate(labels, start=1):
            ttk.Radiobutton(choices, text=label, value=value, variable=rating,
                            style="Toolbutton", command=lambda: save_button.state(["!disabled"])
                            ).grid(row=0, column=value - 1, sticky="ew", padx=3)
            choices.columnconfigure(value - 1, weight=1)
        comment = tk.StringVar()
        ttk.Label(dialog, text="Optional comment").pack(anchor="w", padx=24)
        ttk.Entry(dialog, textvariable=comment).pack(fill="x", padx=24, pady=5)
        def submit():
            if rating.get() not in range(1, 6):
                return
            self.events.put(("evaluation_rating", episode_id, rating.get(), comment.get()))
            dialog.destroy()
        save_button = ttk.Button(dialog, text="Save rating", command=submit, state="disabled")
        save_button.pack(pady=12)
        ttk.Button(dialog, text="Skip rating", command=lambda: (
            self.events.put(("evaluation_rating", episode_id, None, "")), dialog.destroy()
        )).pack()
        dialog.protocol("WM_DELETE_WINDOW", submit)

    # close the controls window
    def close(self):
        self.window.destroy()

class AlignmentViews:
    """
    Two live close-ups, rendered at 10 Hz; main control remains at 50 Hz.
    """

    # create the alignment and depth cameras
    def __init__(self, env, parent):
        import tkinter as tk

        self.env = env
        self.window = tk.Toplevel(parent)
        self.window.title("PHANToM - Alignment cameras")
        self.window.attributes("-topmost", True)
        self.window.protocol("WM_DELETE_WINDOW", self.window.iconify)
        self.window.bind(
            "<KeyPress>",
            lambda event: parent.event_generate("<KeyPress>", keysym=event.keysym, state=event.state),
        )
        scale = min(1.5, (parent.winfo_screenheight() - 140) / 740)
        width, height = int(480 * scale), int(740 * scale)
        left = max(0, parent.winfo_screenwidth() - width - 25)
        self.window.geometry(f"{width}x{height}+{left}+50")
        self.image_label = tk.Label(self.window, bg="#19202a", bd=0)
        self.image_label.pack(fill="both", expand=True)
        self.photo = None
        self.renderer = mujoco.Renderer(env.model, height=320, width=480)
        self.cameras = []
        for _ in range(2):
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.elevation, camera.distance = -5, 0.30
            self.cameras.append(camera)
        # hide robot links only
        target_bodies = {h["body_id"] for h in env._holes.values()}
        self.target_walls = {
            g
            for g in range(env.model.ngeom)
            if env.model.geom_bodyid[g] in target_bodies
            and any(
                s in (mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
                for s in ("_wall_", "_lining_")
            )
        }
        self.hidden = {
            g
            for g in range(env.model.ngeom)
            if env.model.geom_bodyid[g] not in target_bodies | {0} and g != env.peg_geom_id
        }
        self.last_update = 0

    # render closeups and trial status at 10 hz
    def update(self, session):
        from PIL import Image, ImageDraw, ImageFont, ImageTk

        now = time.monotonic()
        if now - self.last_update < 0.1:
            return
        self.last_update = now
        frames = []
        title, color = result_style(session)
        banner = Image.new("RGB", (480, 100), color)
        draw = ImageDraw.Draw(banner)
        draw.text(
            (14, 8),
            title,
            fill="white",
            font=ImageFont.truetype("DejaVuSans-Bold.ttf", 38),
        )
        detail = f"{session.remaining_s:.1f}s remaining" if session.writer else ""
        draw.text(
            (14, 65),
            detail,
            fill="white",
            font=ImageFont.truetype("DejaVuSans.ttf", 19),
        )
        frames.append(np.asarray(banner))
        axis = self.env.data.site_xmat[self.env.hole_entry_site_id].reshape(3, 3)[:, 2]
        azimuth = np.degrees(np.arctan2(axis[1], axis[0])) + 180
        for index, (camera, label) in enumerate(
            zip(self.cameras, ["ALIGNMENT", "DEPTH"])
        ):
            camera.azimuth = azimuth + (80 if index else 0)
            camera.lookat[:] = self.env.data.site_xpos[self.env.hole_entry_site_id]
            self.renderer.update_scene(self.env.data, camera=camera)
            scene = self.renderer.scene
            scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            for g in scene.geoms[: scene.ngeom]:
                if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in self.hidden:
                    g.rgba[3] = 0
                elif (
                    index == 1
                    and g.objtype == mujoco.mjtObj.mjOBJ_GEOM
                    and g.objid in self.target_walls
                ):
                    g.rgba[3] = 0.18
                    g.transparent = True
            frame = Image.fromarray(self.renderer.render())
            ImageDraw.Draw(frame).rectangle((0, 0, 480, 32), fill=(25, 31, 42))
            ImageDraw.Draw(frame).text(
                (12, 5),
                label,
                fill="white",
                font=ImageFont.truetype("DejaVuSans.ttf", 18),
            )
            frames.append(np.asarray(frame))
        pixels = Image.fromarray(np.concatenate(frames, axis=0))
        scale = min(self.image_label.winfo_width() / 480, self.image_label.winfo_height() / 740)
        size = (max(1, int(480 * scale)), max(1, int(740 * scale)))
        self.photo = ImageTk.PhotoImage(pixels.resize(size), master=self.window)
        self.image_label.configure(image=self.photo)

    # release the renderer and camera window
    def close(self):
        self.renderer.close()
        self.window.destroy()
