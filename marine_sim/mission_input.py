"""Select the observers on duty without changing any sampling job or its timetable."""


def with_roster(scene, name):
    if name is None:
        return scene
    rosters = scene.get("duty_rosters", {})
    if name not in rosters:
        raise ValueError(f"Unknown duty roster {name!r}. Available rosters: {list(rosters)}")
    members = rosters[name]
    known = {v["id"] for v in scene["vessels"]}
    if (not isinstance(members, list) or not members or not all(isinstance(v, str) for v in members)
        or len(set(members)) != len(members) or not set(members).issubset(known)):
        raise ValueError(f"Roster {name!r} must list distinct vessel IDs present in the scene")
    participants = set(members)
    active = {key: value for key, value in scene.items() if key not in ("duty_rosters", "default_roster")}
    active["vessels"] = [v for v in scene["vessels"] if v["id"] in participants]
    active["active_roster"] = name
    return active
