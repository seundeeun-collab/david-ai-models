# Entities the builder brain learns to build apps around. Each field: (name, type, required)
ENTITIES = [
 ("task","tasks",[("title","str",True),("notes","str",False),("priority","int",True),("done","bool",True)], "a to-do list app for a small team"),
 ("note","notes",[("title","str",True),("body","str",True),("pinned","bool",True)], "a notes app where people write and pin notes"),
 ("product","products",[("name","str",True),("price","float",True),("stock","int",True)], "a shop inventory app for products, prices and stock"),
 ("booking","bookings",[("guest","str",True),("room","str",True),("nights","int",True),("paid","bool",True)], "a hotel booking app"),
 ("contact","contacts",[("name","str",True),("email","str",True),("phone","str",False)], "a contacts app (a small CRM)"),
 ("expense","expenses",[("label","str",True),("amount","float",True),("category","str",True)], "an expense tracker"),
 ("book","books",[("title","str",True),("author","str",True),("year","int",True),("read","bool",True)], "a reading list app for books"),
 ("event","events",[("name","str",True),("venue","str",True),("capacity","int",True)], "an events app with venues and capacity"),
]
class E:
    def __init__(s, t):
        s.name, s.plural, s.fields, s.purpose = t
        s.Name = s.name.capitalize(); s.Plural = s.plural.capitalize()
        s.first = next(f for f, t, r in s.fields if t == "str" and r)
    def sample(s, f, t, alt=False):
        if t == "str": return ("grace@example.com" if alt else "ada@example.com") if f == "email" else (f"Updated {f}" if alt else f"Sample {f}")
        if t == "int": return 5 if alt else 3
        if t == "float": return 12.25 if alt else 9.5
        return (not alt)
    def body(s, alt=False): return {f: s.sample(f, t, alt) for f, t, r in s.fields}
def all_entities(): return [E(t) for t in ENTITIES]
def lit(v, lang):
    if isinstance(v, bool):
        return {"py": "True" if v else "False"}.get(lang, "true" if v else "false")
    if isinstance(v, str): return '"' + v + '"'
    return repr(v)
def rules(e):
    out = []
    for f, t, r in e.fields:
        if t == "str" and r: out.append(f"`{f}` must be a non-empty string" + (" that contains @" if f == "email" else ""))
        elif t == "str": out.append(f"`{f}` is optional text")
        elif t in ("int", "float"): out.append(f"`{f}` must be a number 0 or more" + (" (whole number)" if t == "int" else ""))
        else: out.append(f"`{f}` must be true or false")
    return out
