"""
Volume Controller Module
========================
Manages Windows system master volume via the Pycaw library.
Provides smoothing to prevent jittery volume changes.
"""

from pycaw.pycaw import AudioUtilities


class VolumeController:
    """
    Controls the Windows system master volume using Pycaw.

    Provides linear percentage mapping on top of the logarithmic
    dB scale used internally by Windows, plus exponential smoothing
    for a fluid user experience.

    Attributes:
        smoothing_factor (float): Weight for the exponential moving
            average (0 = no smoothing, 1 = never changes).
    """

    def __init__(self, smoothing_factor: float = 0.35):
        """
        Initialise the volume controller.

        Args:
            smoothing_factor: Smoothing weight in [0, 1). Higher values
                produce smoother (but more sluggish) transitions.
        """
        # Acquire the default audio endpoint (new Pycaw API)
        speakers = AudioUtilities.GetSpeakers()
        self.volume = speakers.EndpointVolume

        # Query the hardware volume range (in dB)
        vol_range = self.volume.GetVolumeRange()  # (min_dB, max_dB, increment)
        self.min_vol = vol_range[0]  # e.g. -65.25
        self.max_vol = vol_range[1]  # e.g.   0.0

        # Smoothing state
        self.smoothing_factor = smoothing_factor
        self._smoothed_vol = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_volume_from_percentage(self, percent: float) -> float:
        """
        Set the master volume to a given percentage (0–100) with smoothing.

        Args:
            percent: Desired volume percentage (clamped to [0, 100]).

        Returns:
            The actual percentage after smoothing has been applied.
        """
        percent = max(0.0, min(100.0, percent))

        # Apply exponential smoothing
        if self._smoothed_vol is None:
            self._smoothed_vol = percent
        else:
            self._smoothed_vol = (
                self.smoothing_factor * self._smoothed_vol
                + (1 - self.smoothing_factor) * percent
            )

        # Convert smoothed percentage → dB → set
        target_db = self._percent_to_db(self._smoothed_vol)
        self.volume.SetMasterVolumeLevel(target_db, None)

        return self._smoothed_vol

    def get_current_volume_percent(self) -> float:
        """Return the current master volume as a percentage [0, 100]."""
        current_db = self.volume.GetMasterVolumeLevel()
        return self._db_to_percent(current_db)

    def mute(self) -> None:
        """Mute the system volume."""
        self.volume.SetMute(True, None)

    def unmute(self) -> None:
        """Unmute the system volume."""
        self.volume.SetMute(False, None)

    @property
    def is_muted(self) -> bool:
        """Check whether the system is currently muted."""
        return bool(self.volume.GetMute())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _percent_to_db(self, percent: float) -> float:
        """Map a linear percentage [0, 100] to the dB range."""
        return self.min_vol + (self.max_vol - self.min_vol) * (percent / 100.0)

    def _db_to_percent(self, db: float) -> float:
        """Map a dB value back to a linear percentage [0, 100]."""
        if self.max_vol == self.min_vol:
            return 0.0
        return (db - self.min_vol) / (self.max_vol - self.min_vol) * 100.0

    @property
    def vol_range_db(self) -> tuple:
        """Return (min_dB, max_dB) of the audio endpoint."""
        return self.min_vol, self.max_vol
