package com.pict2obj.capture

/** What the user should do next. Mapped to French text in the UI layer. */
enum class Guidance {
    StartingCamera,
    MoveToFindSurface,
    TapToPlaceBox,
    AdjustBox,
    AdjustBoxOnSheet,
    TrackingLost,
    TooDark,
    MovingTooFast,
    NotEnoughDetail,
    RaisePhone,
    AimAtObject,
    MoveCloser,
    MoveBack,
    SlowDown,
    MoveToEmptySpot,
    MoveCloserForDetail,
    MoveToUncovered,
    HoldStill,
    Finished,
}

/** Why the last photo was refused. */
enum class QualityIssue { Blurry, TooDark, TooBright }
