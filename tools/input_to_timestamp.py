"""Functions for handling inputs to convert to pd.Timestamp(s)."""

from typing import overload

import pandas as pd


@overload
def to_timestamp(
    time: str,
    tz_in: str = ...,
    tz_out: str = ...,
    tz_aware: bool = ...,
) -> pd.Timestamp: ...


@overload
def to_timestamp(
    time: pd.Timestamp,
    tz_in: str = ...,
    tz_out: str = ...,
    tz_aware: bool = ...,
) -> pd.Timestamp: ...


@overload
def to_timestamp(
    time: pd.Series,
    tz_in: str = ...,
    tz_out: str = ...,
    tz_aware: bool = ...,
) -> pd.Series: ...


@overload
def to_timestamp(
    time: pd.DatetimeIndex,
    tz_in: str = ...,
    tz_out: str = ...,
    tz_aware: bool = ...,
) -> pd.DatetimeIndex: ...


def to_timestamp(
    time: str | pd.Timestamp | pd.Series | pd.DatetimeIndex,
    tz_in: str = "UTC",
    tz_out: str = "UTC",
    tz_aware: bool = True,
) -> pd.Timestamp | pd.Series | pd.DatetimeIndex:
    """Convert any input to pd.Timestamp.

    Args:
        time (str | pd.Timestamp | pd.Series | pd.DatetimeIndex): Input time.
        tz_in (str, optional): Timezone of the input time.
            Ignored if input is already tz-aware.
            Defaults to "UTC".
        tz_out (str, optional): Timezone of the output time.
            Defaults to "UTC".
        tz_aware (bool, optional): Whether the output timestamp should be timezone-aware.
            Conversion to tz_out will be done regardless of this flag, but the timezone
            information will be removed if tz_aware is False.
            Defaults to True.

    Returns:
        pd.Timestamp | pd.Series | pd.DatetimeIndex: Timestamp with format as requested.
    """
    if isinstance(time, str):
        ts = pd.Timestamp(time, tz=tz_in).tz_convert(tz_out)
        return ts if tz_aware else ts.tz_localize(None)

    elif isinstance(time, pd.Timestamp):
        localized = time if time.tzinfo is not None else time.tz_localize(tz_in)
        ts = localized.tz_convert(tz_out)
        return ts if tz_aware else ts.tz_localize(None)

    elif isinstance(time, pd.Series):
        localized_s: pd.Series = (
            time if time.dt.tz is not None else time.dt.tz_localize(tz_in)
        )
        converted_s = localized_s.dt.tz_convert(tz_out)
        return converted_s if tz_aware else converted_s.dt.tz_localize(None)

    elif isinstance(time, pd.DatetimeIndex):
        localized_idx = time if time.tz is not None else time.tz_localize(tz_in)
        converted_idx = localized_idx.tz_convert(tz_out)
        return converted_idx if tz_aware else converted_idx.tz_localize(None)

    else:
        raise ValueError(
            f"Unsupported type for time: {type(time)}. Must be str, pd.Timestamp,"
            " pd.Series, or pd.DatetimeIndex."
        )
