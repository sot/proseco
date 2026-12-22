from astropy.table import Table


class JupiterPositionTable(Table):
    """
    A subclass of astropy Table for Jupiter positions.

    This is mainly to provide a specific docstring and type alias, but it does
    implicitly document that the table should have 'time', 'row', and 'col' columns
    and provides an `empty` class method to create an empty table with those columns.
    """

    @classmethod
    def empty(cls):
        return cls({"time": [], "row": [], "col": []})


# Radius (deg) around the pointing for the quick Earth-based check of whether Jupiter
# could be on the ACA CCD (jupiter_may_be_on_ccd). Only when Jupiter is inside this
# radius at the middle of the observation are the full CCD positions computed.
# Jupiter on the CCD, including the 10-pixel pad used in get_jupiter_position, is at
# most 1.02 deg from the pointing. Earth-centred and Chandra-centred directions to
# Jupiter differ by about 0.01 deg, and Jupiter moves at most 0.242 deg/day, so 2 deg
# covers Jupiter on the CCD at any time in an observation of up to about 8 days.
quick_check_radius_deg = 2.0

# Date range when jupiter vmag >= -2.0 (dim) and doesn't need to be checked.
exclude_dates = [
    {"start": "2024:128:03:25:16.500", "stop": "2024:162:18:00:48.500"},
    {"start": "2025:115:15:28:12.500", "stop": "2025:246:23:43:03.500"},
    {"start": "2026:123:09:50:55.500", "stop": "2026:304:08:56:43.500"},
    {"start": "2027:139:00:21:41.500", "stop": "2027:348:07:56:35.500"},
    {"start": "2028:162:01:00:04.500", "stop": "2029:016:00:45:56.500"},
    {"start": "2029:192:13:47:11.500", "stop": "2030:041:03:26:27.500"},
    {"start": "2030:234:04:44:40.500", "stop": "2031:001:01:00:03.000"},
]
