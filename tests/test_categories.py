import pytest

from tools.categories import (
    CATEGORIES,
    UNSUPPORTED,
    UnknownCategory,
    Unsupported,
    describe_table,
    lookup,
    normalize,
)


@pytest.mark.parametrize("name", ["船", "ship", " Ship ", "boat"])
def test_name_alias_and_prompt_find_the_same_entry(name):
    category = lookup(name)
    assert category.name == "船"
    assert category.prompts == ("boat",)
    assert category.threshold == 0.5
    assert category.reliability == "count"


def test_vehicles_use_two_prompts():
    category = lookup("车辆")
    assert category.prompts == ("car", "truck")
    assert category.threshold == 0.35
    assert category.reliability == "presence"


def test_english_phrase_outside_the_table_is_unverified():
    category = lookup("Swimming  Pool")
    assert category.prompts == ("swimming pool",)
    assert category.threshold == 0.5
    assert category.reliability == "unverified"


@pytest.mark.parametrize("name", ["机场", "airport", "Golf Course"])
def test_large_facilities_point_to_ask_image(name):
    with pytest.raises(Unsupported, match="ask_image"):
        lookup(name)


@pytest.mark.parametrize("name", ["游泳馆", "", "x" * 65])
def test_other_names_ask_for_an_english_phrase(name):
    with pytest.raises(UnknownCategory, match="English noun phrase"):
        lookup(name)


def test_every_key_belongs_to_one_entry():
    # A key listed twice would silently map to whichever entry came last.
    keys = [
        normalize(key) for c in CATEGORIES for key in {c.name, *c.prompts, *c.aliases}
    ]
    keys += [
        normalize(key)
        for name, english in UNSUPPORTED.items()
        for key in (name, english)
    ]
    assert len(keys) == len(set(keys))


def test_description_lists_every_category():
    text = describe_table()
    assert all(category.name in text for category in CATEGORIES)
    assert all(name in text for name in UNSUPPORTED)
