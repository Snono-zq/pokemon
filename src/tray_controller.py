"""System tray icon, unified Chinese menus, multi-pet switching, hot-reload,
and persistence coordinator.

Bridges `ConfigStore`, `PetRegistry`, `AssetLoader`, `AnimationEngine`, and
`PetWindow` while keeping the Windows system tray icon and right-click context
menus synchronized.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Final

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction, QActionGroup, QIcon
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from src.animation_engine import AnimationEngine
from src.asset_loader import AssetLoader, AssetLoadError, PetAssetPack, build_pet_icon
from src.asset_protocol import BUILTIN_STATE_LABELS
from src.config_store import ConfigStore, UserConfig
from src.pet_registry import PetRegistry
from src.pet_window import PetWindow
from src.speech_bubble import DialogueStore

SUPPORTED_MENU_SCALES: Final[tuple[int, ...]] = (2, 3, 4, 5)
SUPPORTED_IDLE_INTERVALS: Final[tuple[tuple[int, str], ...]] = (
    (5, "5 秒"),
    (10, "10 秒"),
    (60, "60 秒"),
    (0, "一直待机（不播彩蛋）"),
)
SUPPORTED_SPEECH_FREQUENCIES: Final[tuple[tuple[str, str], ...]] = (
    ("high", "高（频繁）"),
    ("medium", "中（默认）"),
    ("low", "低（偶尔）"),
    ("off", "关闭"),
)
STATE_DISPLAY_LABELS: Final[dict[str, str]] = BUILTIN_STATE_LABELS


def build_icon_from_pet_pack(pet_pack: PetAssetPack) -> QIcon:
    """Create a crisp multi-size `QIcon` directly from the default state's first frame."""
    return build_pet_icon(pet_pack)


def format_state_label(state_name: str, label: str | None = None) -> str:
    """Return the user-facing Chinese menu label for an animation state."""
    if label and label.strip():
        return label.strip()
    return STATE_DISPLAY_LABELS.get(state_name, state_name)


class _MenuBundle:
    """Tracks the actions of a single QMenu instance for synchronized updates."""

    def __init__(self, menu: QMenu) -> None:
        self.menu: QMenu = menu
        self.toggle_visibility_action: QAction | None = None
        self.hide_only_action: QAction | None = None
        self.pet_menu: QMenu | None = None
        self.pet_group: QActionGroup | None = None
        self.pet_actions: dict[str, QAction] = {}
        self.state_menu: QMenu | None = None
        self.state_group: QActionGroup | None = None
        self.state_actions: dict[str, QAction] = {}
        self.idle_interval_menu: QMenu | None = None
        self.idle_interval_group: QActionGroup | None = None
        self.idle_interval_actions: dict[int, QAction] = {}
        self.speech_frequency_menu: QMenu | None = None
        self.speech_frequency_group: QActionGroup | None = None
        self.speech_frequency_actions: dict[str, QAction] = {}
        self.scale_menu: QMenu | None = None
        self.scale_group: QActionGroup | None = None
        self.scale_actions: dict[int, QAction] = {}
        self.always_on_top_action: QAction | None = None
        self.random_actions_action: QAction | None = None
        self.reload_action: QAction | None = None
        self.reset_position_action: QAction | None = None
        self.quit_action: QAction | None = None


class TrayController(QObject):
    """Coordinates system tray controls, multi-pet menus, hot-reload, and config saving."""

    assets_reloaded = Signal(str)
    assets_reload_failed = Signal(str)
    pet_switched = Signal(str, str)       # (pet_id, pet_name)
    pet_switch_failed = Signal(str, str)  # (pet_id, error_message)

    def __init__(
        self,
        engine: AnimationEngine,
        window: PetWindow,
        config_store: ConfigStore,
        config: UserConfig,
        *,
        pet_registry: PetRegistry | None = None,
        dialogue_store: DialogueStore | None = None,
        asset_loader_fn: Callable[[], PetAssetPack] | None = None,
        pet_dir_override: Path | None = None,
        show_notifications: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine: AnimationEngine = engine
        self._window: PetWindow = window
        self._config_store: ConfigStore = config_store
        self._config: UserConfig = config
        self._pet_registry: PetRegistry = (
            pet_registry if pet_registry is not None else PetRegistry()
        )
        self._dialogue_store: DialogueStore = (
            dialogue_store if dialogue_store is not None else DialogueStore()
        )
        self._asset_loader_fn: Callable[[], PetAssetPack] | None = asset_loader_fn
        self._pet_dir_override: Path | None = pet_dir_override
        self._show_notifications: bool = show_notifications
        self._quitting: bool = False
        self._cleaned_up: bool = False

        # System tray icon
        self._tray_icon: QSystemTrayIcon = QSystemTrayIcon(self)
        self._update_tray_appearance(self._engine.pet_pack)

        # Synchronized menus for tray right-click and pet window right-click
        self._tray_bundle: _MenuBundle = self._build_menu(for_tray=True)
        self._window_bundle: _MenuBundle = self._build_menu(for_tray=False)
        self._tray_bundle.menu.aboutToShow.connect(self.refresh_pet_menu)
        self._tray_icon.setContextMenu(self._tray_bundle.menu)

        # Connect tray interactions and window/engine events
        self._tray_icon.activated.connect(self._on_tray_activated)
        self._window.set_context_menu_provider(self.get_window_context_menu)
        self._window.position_changed.connect(self._on_window_position_changed)
        self._window.scale_changed.connect(self._on_window_scale_changed)
        self._window.always_on_top_changed.connect(self._on_window_always_on_top_changed)
        self._window.random_actions_changed.connect(self._on_window_random_actions_changed)
        self._window.idle_interval_changed.connect(self._on_window_idle_interval_changed)
        self._window.speech_frequency_changed.connect(self._on_window_speech_frequency_changed)
        self._window.visibility_changed.connect(self._on_window_visibility_changed)
        self._window.close_requested.connect(self.request_quit)
        self._engine.state_changed.connect(self._on_engine_state_changed)

        self.sync_menu_states()

    @property
    def tray_icon(self) -> QSystemTrayIcon:
        """Return the managed `QSystemTrayIcon`."""
        return self._tray_icon

    @property
    def pet_registry(self) -> PetRegistry:
        """Return the `PetRegistry` used for multi-pet discovery and loading."""
        return self._pet_registry

    @property
    def tray_menu(self) -> QMenu:
        """Return the tray right-click `QMenu`."""
        return self._tray_bundle.menu

    @property
    def window_menu(self) -> QMenu:
        """Return the pet window right-click `QMenu`."""
        return self._window_bundle.menu

    @property
    def config(self) -> UserConfig:
        """Return the active `UserConfig` instance."""
        return self._config

    @property
    def tray_pet_actions(self) -> dict[str, QAction]:
        """Return pet switch `QAction` mapping on the tray menu."""
        return self._tray_bundle.pet_actions

    @property
    def window_pet_actions(self) -> dict[str, QAction]:
        """Return pet switch `QAction` mapping on the window context menu."""
        return self._window_bundle.pet_actions

    @property
    def tray_state_actions(self) -> dict[str, QAction]:
        """Return state switch `QAction` mapping on the tray menu."""
        return self._tray_bundle.state_actions

    @property
    def window_state_actions(self) -> dict[str, QAction]:
        """Return state switch `QAction` mapping on the window context menu."""
        return self._window_bundle.state_actions

    @property
    def tray_idle_interval_actions(self) -> dict[int, QAction]:
        """Return idle duration `QAction` mapping (`5`, `10`, `60`, `0`) on the tray menu."""
        return self._tray_bundle.idle_interval_actions

    @property
    def window_idle_interval_actions(self) -> dict[int, QAction]:
        """Return idle duration `QAction` mapping (`5`, `10`, `60`, `0`) on the window menu."""
        return self._window_bundle.idle_interval_actions

    @property
    def tray_speech_frequency_actions(self) -> dict[str, QAction]:
        """Return speech frequency `QAction` mapping (`high`/`medium`/`low`/`off`) on tray menu."""
        return self._tray_bundle.speech_frequency_actions

    @property
    def window_speech_frequency_actions(self) -> dict[str, QAction]:
        """Return speech frequency `QAction` mapping (`high`/`medium`/`low`/`off`) on window menu."""
        return self._window_bundle.speech_frequency_actions

    @property
    def tray_scale_actions(self) -> dict[int, QAction]:
        """Return scale `QAction` mapping on the tray menu."""
        return self._tray_bundle.scale_actions

    @property
    def window_scale_actions(self) -> dict[int, QAction]:
        """Return scale `QAction` mapping on the window context menu."""
        return self._window_bundle.scale_actions

    @property
    def toggle_visibility_action(self) -> QAction | None:
        """Return the dynamic show/hide `QAction` on the tray menu."""
        return self._tray_bundle.toggle_visibility_action

    @property
    def tray_always_on_top_action(self) -> QAction | None:
        """Return the always-on-top toggle `QAction` on the tray menu."""
        return self._tray_bundle.always_on_top_action

    @property
    def window_always_on_top_action(self) -> QAction | None:
        """Return the always-on-top toggle `QAction` on the window menu."""
        return self._window_bundle.always_on_top_action

    @property
    def tray_random_actions_action(self) -> QAction | None:
        """Return the random-actions toggle `QAction` on the tray menu."""
        return self._tray_bundle.random_actions_action

    @property
    def window_random_actions_action(self) -> QAction | None:
        """Return the random-actions toggle `QAction` on the window menu."""
        return self._window_bundle.random_actions_action

    @property
    def tray_pet_menu_action(self) -> QAction | None:
        """Return the `切换宠物` submenu action on the tray menu."""
        return (
            self._tray_bundle.pet_menu.menuAction()
            if self._tray_bundle.pet_menu is not None
            else None
        )

    @property
    def window_pet_menu_action(self) -> QAction | None:
        """Return the `切换宠物` submenu action on the window menu."""
        return (
            self._window_bundle.pet_menu.menuAction()
            if self._window_bundle.pet_menu is not None
            else None
        )

    def show_tray(self) -> None:
        """Display the system tray icon when a system tray is available."""
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray_icon.show()

    def get_window_context_menu(self) -> QMenu:
        """Refresh discovered pets, sync actions, and return the pet context menu."""
        self.refresh_pet_menu()
        return self._window_bundle.menu

    def _update_tray_appearance(self, pet_pack: PetAssetPack) -> None:
        """Refresh tray icon pixmap and tooltip from the active `PetAssetPack`."""
        self._tray_icon.setIcon(build_icon_from_pet_pack(pet_pack))
        self._tray_icon.setToolTip(f"像素桌宠 - {pet_pack.name}")

    def _build_menu(self, *, for_tray: bool) -> _MenuBundle:
        """Construct either the system tray menu or the pet window context menu."""
        menu = QMenu()
        bundle = _MenuBundle(menu)

        if for_tray:
            toggle_action = QAction("隐藏挂件", menu)
            toggle_action.triggered.connect(self.toggle_pet_visibility)
            menu.addAction(toggle_action)
            bundle.toggle_visibility_action = toggle_action
            menu.addSeparator()

        # Multi-pet selection submenu
        pet_menu = QMenu("切换宠物", menu)
        pet_group = QActionGroup(pet_menu)
        pet_group.setExclusive(True)
        menu.addMenu(pet_menu)
        bundle.pet_menu = pet_menu
        bundle.pet_group = pet_group
        self._populate_pet_submenu(bundle)

        # Dynamic state/action selection submenu
        state_menu = QMenu("切换状态", menu)
        state_group = QActionGroup(state_menu)
        state_group.setExclusive(True)
        menu.addMenu(state_menu)
        bundle.state_menu = state_menu
        bundle.state_group = state_group
        self._populate_state_submenu(bundle)

        # Idle duration selection submenu (5s / 10s / 60s / always idle)
        idle_menu = QMenu("待机时长", menu)
        idle_group = QActionGroup(idle_menu)
        idle_group.setExclusive(True)
        for seconds, label_text in SUPPORTED_IDLE_INTERVALS:
            action = QAction(label_text, idle_menu)
            action.setCheckable(True)
            action.setData(seconds)
            action.triggered.connect(
                lambda checked, sec=seconds: self._on_menu_select_idle_interval(sec)
            )
            idle_group.addAction(action)
            idle_menu.addAction(action)
            bundle.idle_interval_actions[seconds] = action
        menu.addMenu(idle_menu)
        bundle.idle_interval_menu = idle_menu
        bundle.idle_interval_group = idle_group

        # Speech bubble frequency selection submenu (high / medium / low / off)
        speech_menu = QMenu("对话频率", menu)
        speech_group = QActionGroup(speech_menu)
        speech_group.setExclusive(True)
        for freq_key, label_text in SUPPORTED_SPEECH_FREQUENCIES:
            action = QAction(label_text, speech_menu)
            action.setCheckable(True)
            action.setData(freq_key)
            action.triggered.connect(
                lambda checked, key=freq_key: self._on_menu_select_speech_frequency(key)
            )
            speech_group.addAction(action)
            speech_menu.addAction(action)
            bundle.speech_frequency_actions[freq_key] = action
        menu.addMenu(speech_menu)
        bundle.speech_frequency_menu = speech_menu
        bundle.speech_frequency_group = speech_group

        # Scale selection submenu
        scale_menu = QMenu("缩放倍率", menu)
        scale_group = QActionGroup(scale_menu)
        scale_group.setExclusive(True)
        for factor in SUPPORTED_MENU_SCALES:
            action = QAction(f"{factor}x", scale_menu)
            action.setCheckable(True)
            action.setData(factor)
            action.triggered.connect(
                lambda checked, s=factor: self._on_menu_select_scale(s)
            )
            scale_group.addAction(action)
            scale_menu.addAction(action)
            bundle.scale_actions[factor] = action
        menu.addMenu(scale_menu)
        bundle.scale_menu = scale_menu
        bundle.scale_group = scale_group

        # Always-on-top toggle
        top_action = QAction("始终置顶", menu)
        top_action.setCheckable(True)
        top_action.triggered.connect(self._on_menu_toggle_always_on_top)
        menu.addAction(top_action)
        bundle.always_on_top_action = top_action

        # Autonomous random extended actions toggle
        random_action = QAction("随机动作", menu)
        random_action.setCheckable(True)
        random_action.triggered.connect(self._on_menu_toggle_random_actions)
        menu.addAction(random_action)
        bundle.random_actions_action = random_action

        menu.addSeparator()

        # Asset hot-reload
        reload_action = QAction("重新加载素材", menu)
        reload_action.triggered.connect(lambda _checked=False: self.reload_assets())
        menu.addAction(reload_action)
        bundle.reload_action = reload_action

        # Reset window position
        reset_pos_action = QAction("重置位置", menu)
        reset_pos_action.triggered.connect(lambda _checked=False: self.reset_position())
        menu.addAction(reset_pos_action)
        bundle.reset_position_action = reset_pos_action

        if not for_tray:
            hide_action = QAction("隐藏挂件", menu)
            hide_action.triggered.connect(lambda _checked=False: self.hide_pet())
            menu.addAction(hide_action)
            bundle.hide_only_action = hide_action

        menu.addSeparator()

        # Exit
        quit_action = QAction("退出", menu)
        quit_action.triggered.connect(lambda _checked=False: self.request_quit())
        menu.addAction(quit_action)
        bundle.quit_action = quit_action

        return bundle

    def _populate_pet_submenu(self, bundle: _MenuBundle) -> None:
        """Rebuild the `切换宠物` submenu actions from `PetRegistry.list_pets()`."""
        if bundle.pet_menu is None or bundle.pet_group is None:
            return
        for existing in list(bundle.pet_actions.values()):
            bundle.pet_group.removeAction(existing)
            bundle.pet_menu.removeAction(existing)
        bundle.pet_actions.clear()

        entries: list[tuple[str, str]] = [
            (summary.pet_id, summary.name) for summary in self._pet_registry.list_pets()
        ]
        active_pack = self._engine.pet_pack
        if all(pet_id != active_pack.pet_id for pet_id, _ in entries):
            entries.insert(0, (active_pack.pet_id, active_pack.name))

        name_counts: dict[str, int] = {}
        for _, display_name in entries:
            name_counts[display_name] = name_counts.get(display_name, 0) + 1

        for pet_id, display_name in entries:
            label = (
                f"{display_name} ({pet_id})"
                if name_counts[display_name] > 1
                else display_name
            )
            action = QAction(label, bundle.pet_menu)
            action.setCheckable(True)
            action.setData(pet_id)
            action.triggered.connect(
                lambda checked, pid=pet_id: self.switch_pet(pid)
            )
            bundle.pet_group.addAction(action)
            bundle.pet_menu.addAction(action)
            bundle.pet_actions[pet_id] = action

        # Keep single-pet menus clean by hiding `切换宠物` unless > 1 pets exist.
        bundle.pet_menu.menuAction().setVisible(len(entries) > 1)

    def _populate_state_submenu(self, bundle: _MenuBundle) -> None:
        """Rebuild the `切换状态` submenu dynamically using each action's `label`."""
        if bundle.state_menu is None or bundle.state_group is None:
            return
        for existing in list(bundle.state_actions.values()):
            bundle.state_group.removeAction(existing)
            bundle.state_menu.removeAction(existing)
        bundle.state_actions.clear()

        for state_name, state_anim in self._engine.pet_pack.states.items():
            label_text = format_state_label(state_name, state_anim.label)
            action = QAction(label_text, bundle.state_menu)
            action.setCheckable(True)
            action.setData(state_name)
            action.triggered.connect(
                lambda checked, name=state_name: self._on_menu_select_state(name)
            )
            bundle.state_group.addAction(action)
            bundle.state_menu.addAction(action)
            bundle.state_actions[state_name] = action

    def refresh_pet_menu(self) -> None:
        """Re-scan available pets and synchronize both tray and window menus."""
        self._populate_pet_submenu(self._tray_bundle)
        self._populate_pet_submenu(self._window_bundle)
        self.sync_menu_states()

    def sync_menu_states(self) -> None:
        """Synchronize checked indicators and dynamic labels across both menus."""
        current_pet_id = self._engine.pet_pack.pet_id
        current_state = self._engine.current_state
        current_scale = self._window.scale
        always_on_top = self._window.always_on_top
        random_actions_enabled = self._window.random_actions_enabled
        current_idle_interval = self._window.idle_interval_seconds
        current_speech_frequency = self._window.speech_frequency
        is_visible = self._window.isVisible()

        for bundle in (self._tray_bundle, self._window_bundle):
            if bundle.toggle_visibility_action is not None:
                bundle.toggle_visibility_action.setText(
                    "隐藏挂件" if is_visible else "显示挂件"
                )

            for pet_id, action in bundle.pet_actions.items():
                action.setChecked(pet_id == current_pet_id)

            for state_name, action in bundle.state_actions.items():
                action.setChecked(state_name == current_state)

            for seconds, action in bundle.idle_interval_actions.items():
                action.setChecked(seconds == current_idle_interval)

            for freq_key, action in bundle.speech_frequency_actions.items():
                action.setChecked(freq_key == current_speech_frequency)

            for factor, action in bundle.scale_actions.items():
                action.setChecked(factor == current_scale)

            if bundle.always_on_top_action is not None:
                bundle.always_on_top_action.setChecked(always_on_top)

            if bundle.random_actions_action is not None:
                bundle.random_actions_action.setChecked(random_actions_enabled)

    def show_pet(self) -> None:
        """Restore visibility of the pet widget and bring it forward."""
        self._window.show()
        self._window.raise_()
        self._window.activateWindow()
        self.sync_menu_states()

    def hide_pet(self) -> None:
        """Hide the pet widget while keeping the system tray process resident."""
        self._window.hide()
        self.sync_menu_states()

    def toggle_pet_visibility(self) -> None:
        """Toggle between showing and hiding the pet widget."""
        if self._window.isVisible():
            self.hide_pet()
        else:
            self.show_pet()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        """Toggle pet visibility on left single-click or double-click of the tray icon."""
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_pet_visibility()

    def _on_menu_select_state(self, state_name: str) -> None:
        """Switch animation state manually from menu without auto-interruption."""
        if state_name in self._engine.pet_pack.states:
            self._window.apply_manual_state(state_name)
            self.sync_menu_states()

    def _on_menu_select_scale(self, scale: int) -> None:
        """Apply a new integer scale factor from menu."""
        self._window.set_scale(scale)

    def _on_menu_toggle_always_on_top(self, checked: bool) -> None:
        """Apply always-on-top preference from menu."""
        self._window.set_always_on_top(bool(checked))

    def _on_menu_toggle_random_actions(self, checked: bool) -> None:
        """Apply autonomous random-actions preference from menu."""
        self._window.set_random_actions_enabled(bool(checked))

    def _on_menu_select_idle_interval(self, seconds: int) -> None:
        """Apply idle wait duration (`5`/`10`/`60`/`0`) from right-click or tray menu."""
        self._window.set_idle_interval_seconds(seconds)

    def _on_menu_select_speech_frequency(self, frequency: str) -> None:
        """Apply speech bubble popup frequency (`high`/`medium`/`low`/`off`) from menu."""
        self._window.set_speech_frequency(frequency)

    def _on_engine_state_changed(self, _state_name: str) -> None:
        self.sync_menu_states()

    def _on_window_visibility_changed(self, _visible: bool) -> None:
        self.sync_menu_states()

    def _on_window_position_changed(self, x: int, y: int) -> None:
        self._config.position = (x, y)
        self.save_config()

    def _on_window_scale_changed(self, scale: int) -> None:
        self._config.scale = scale
        if self._config.position is not None:
            self._config.position = (self._window.x(), self._window.y())
        self.save_config()
        self.sync_menu_states()

    def _on_window_always_on_top_changed(self, enabled: bool) -> None:
        self._config.always_on_top = enabled
        self.save_config()
        self.sync_menu_states()

    def _on_window_random_actions_changed(self, enabled: bool) -> None:
        self._config.random_actions_enabled = enabled
        self._config.idle_interval_seconds = self._window.idle_interval_seconds
        self.save_config()
        self.sync_menu_states()

    def _on_window_idle_interval_changed(self, seconds: int) -> None:
        self._config.idle_interval_seconds = seconds
        self._config.random_actions_enabled = seconds > 0
        self.save_config()
        self.sync_menu_states()

    def _on_window_speech_frequency_changed(self, frequency: str) -> None:
        self._config.speech_frequency = frequency
        self.save_config()
        self.sync_menu_states()

    def reset_position(self) -> None:
        """Return the pet widget to the default bottom-right anchor and persist."""
        self._window.move_to_default_position()
        self._config.position = None
        self.save_config()

    def _load_fresh_pack(self) -> PetAssetPack:
        """Load the active pet pack using the configured loader strategy."""
        if self._asset_loader_fn is not None:
            return self._asset_loader_fn()
        if self._pet_dir_override is not None:
            return AssetLoader.load_from_dir(
                self._pet_dir_override,
                pet_id=self._config.pet_id,
            )
        return self._pet_registry.load_pet(self._config.pet_id)

    def switch_pet(self, pet_id: str) -> tuple[bool, str]:
        """Hot-switch to another pet pack from `PetRegistry`, with safe fallback on error."""
        try:
            new_pack = self._pet_registry.load_pet(pet_id)
        except AssetLoadError as exc:
            error_msg = str(exc)
            print(
                f"[WARN] Failed to switch to pet '{pet_id}', keeping current pet: {error_msg}",
                file=sys.stderr,
            )
            self.sync_menu_states()
            self.pet_switch_failed.emit(pet_id, error_msg)
            if self._show_notifications and self._tray_icon.isVisible():
                self._tray_icon.showMessage(
                    "切换宠物失败",
                    f"已保留当前宠物继续运行：{error_msg}",
                    QSystemTrayIcon.MessageIcon.Warning,
                    4000,
                )
            return False, error_msg

        self._pet_dir_override = None
        self._config.pet_id = pet_id
        self.save_config()

        self._engine.reload_assets(new_pack)
        self._window.set_idle_dialogues(self._dialogue_store.load_idle_lines())
        self._update_tray_appearance(new_pack)
        self._window.refresh_window_icon()
        self._populate_state_submenu(self._tray_bundle)
        self._populate_state_submenu(self._window_bundle)
        self._populate_pet_submenu(self._tray_bundle)
        self._populate_pet_submenu(self._window_bundle)
        self.sync_menu_states()

        success_msg = f"已切换宠物：{new_pack.name}"
        self.pet_switched.emit(pet_id, new_pack.name)
        if self._show_notifications and self._tray_icon.isVisible():
            self._tray_icon.showMessage(
                "像素桌宠",
                success_msg,
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )
        return True, success_msg

    def reload_assets(self) -> tuple[bool, str]:
        """Hot-reload external pet assets, keeping old assets active on any error."""
        try:
            new_pack = self._load_fresh_pack()
        except AssetLoadError as exc:
            error_msg = str(exc)
            print(f"[WARN] Asset reload failed, keeping previous assets: {error_msg}", file=sys.stderr)
            self.assets_reload_failed.emit(error_msg)
            if self._show_notifications and self._tray_icon.isVisible():
                self._tray_icon.showMessage(
                    "素材重载失败",
                    f"已保留旧素材继续运行：{error_msg}",
                    QSystemTrayIcon.MessageIcon.Warning,
                    4000,
                )
            return False, error_msg

        self._engine.reload_assets(new_pack)
        self._window.set_idle_dialogues(self._dialogue_store.load_idle_lines())
        self._update_tray_appearance(new_pack)
        self._window.refresh_window_icon()
        self._populate_state_submenu(self._tray_bundle)
        self._populate_state_submenu(self._window_bundle)
        self._populate_pet_submenu(self._tray_bundle)
        self._populate_pet_submenu(self._window_bundle)
        self.sync_menu_states()

        success_msg = f"已重新加载素材：{new_pack.name}"
        self.assets_reloaded.emit(new_pack.name)
        if self._show_notifications and self._tray_icon.isVisible():
            self._tray_icon.showMessage(
                "像素桌宠",
                success_msg,
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )
        return True, success_msg

    def save_config(self) -> None:
        """Persist current user preferences via `ConfigStore`."""
        try:
            self._config_store.save(self._config)
        except OSError as exc:
            print(f"[WARN] Failed to save user config: {exc}", file=sys.stderr)

    def cleanup(self) -> None:
        """Stop timers and explicitly hide the tray icon to avoid Windows ghost icons."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self._engine.stop()
        self._window.hide_speech_bubble()
        self._tray_icon.hide()

    def request_quit(self) -> None:
        """Save config, clean up tray icon, close window, and exit the Qt event loop."""
        if self._quitting:
            return
        self._quitting = True
        self.save_config()
        self.cleanup()
        self._window.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()
