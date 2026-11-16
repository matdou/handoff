"""Mind2Web's page representation: the cleaned HTML pruned to a set of candidate elements, written compactly.

Ported from github.com/OSU-NLP-Group/Mind2Web (src/data_utils/dom_utils.py, MIT License, Copyright (c) 2023 OSU
Natural Language Processing). As in Synapse and AWM, candidates keep their real backend_node_id as `id=` (MindAct
renumbers them), so a model's answer names the element directly. Otherwise the logic is unchanged.
"""

import copy
import re

from lxml import etree

# The attributes that describe an element, in the order they are written.
ATTRIBUTES = [
    "role", "aria_role", "type", "alt", "aria_description", "aria_label", "label", "title", "name", "text_value",
    "value", "placeholder", "input_checked", "input_value", "option_selected", "class",
]
UNINFORMATIVE = {"hidden", "none", "presentation", "null", "undefined"}
HTML_ESCAPES = [
    ("&quot;", '"'), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&nbsp;", " "), ("&ndash;", "-"), ("&rsquo;", "'"),
    ("&lsquo;", "'"), ("&ldquo;", '"'), ("&rdquo;", '"'), ("&#39;", "'"), ("&#40;", "("), ("&#41;", ")"),
]


def get_descendants(node, max_depth: int, current_depth: int = 0) -> list:
    if current_depth > max_depth:
        return []
    descendants = []
    for child in node:
        descendants.append(child)
        descendants.extend(get_descendants(child, max_depth, current_depth + 1))
    return descendants


def prune_tree(dom_tree, candidate_set: list[str], max_depth: int = 5, max_children: int = 50, max_sibling: int = 3):
    """A copy of the tree with only the candidates, their ancestors, some descendants and nearby siblings. Only the
    candidates keep their backend_node_id."""
    nodes_to_keep = set()
    for candidate_id in candidate_set:
        candidate_node = dom_tree.xpath(f'//*[@backend_node_id="{candidate_id}"]')[0]
        nodes_to_keep.add(candidate_node.attrib["backend_node_id"])
        nodes_to_keep.update(x.attrib.get("backend_node_id", "") for x in candidate_node.xpath("ancestor::*"))
        nodes_to_keep.update(
            [x.attrib.get("backend_node_id", "") for x in get_descendants(candidate_node, max_depth)][:max_children]
        )
        parent = candidate_node.getparent()
        if parent is not None:
            siblings = [x for x in parent.getchildren() if x.tag != "text"]
            idx_in_sibling = siblings.index(candidate_node)
            nodes_to_keep.update(
                x.attrib.get("backend_node_id", "")
                for x in siblings[max(0, idx_in_sibling - max_sibling): idx_in_sibling + max_sibling + 1]
            )
    new_tree = copy.deepcopy(dom_tree)
    for node in new_tree.xpath("//*")[::-1]:
        owner = node if node.tag != "text" else node.getparent()
        is_keep = owner.attrib.get("backend_node_id", "") in nodes_to_keep
        is_candidate = owner.attrib.get("backend_node_id", "") in candidate_set
        if not is_keep and node.getparent() is not None:
            node.getparent().remove(node)
        else:
            if not is_candidate or node.tag == "text":
                node.attrib.pop("backend_node_id", None)
            if (
                len(node.attrib) == 0
                and not any(x.tag == "text" for x in node.getchildren())
                and node.getparent() is not None
                and node.tag != "text"
                and len(node.getchildren()) <= 1
            ):  # an empty wrapper: move its children up into its parent
                for child in node.getchildren():
                    node.addprevious(child)
                node.getparent().remove(node)
    return new_tree


def get_attribute_repr(node, max_value_length: int = 5, max_length: int = 20):
    """Replace the node's attributes with `id` (its backend_node_id, if kept) and `meta` (its descriptive values)."""
    attr_values_set = set()
    attr_values = ""
    for attr in ATTRIBUTES:
        if attr in node.attrib and node.attrib[attr] is not None:
            value = node.attrib[attr].lower()
            if value in UNINFORMATIVE or value.startswith("http"):
                continue
            value = " ".join([v for v in value.split() if len(v) < 15][:max_value_length])
            if value and value not in attr_values_set:
                attr_values_set.add(value)
                attr_values += value + " "
    uid = node.attrib.get("backend_node_id", "")
    node.attrib.clear()
    if uid:
        node.attrib["id"] = uid
    if attr_values:
        node.attrib["meta"] = " ".join(attr_values.split()[:max_length])


def get_tree_repr(tree, max_value_length: int = 5, max_length: int = 20) -> str:
    """The tree as compact HTML, e.g. `<html> <div> <button id=136 meta=submit> Search </button> </div> </html>`
    (Mind2Web's keep_html_brackets=True)."""
    tree = etree.fromstring(tree) if isinstance(tree, str) else copy.deepcopy(tree)
    for node in tree.xpath("//*"):
        if node.tag != "text":
            get_attribute_repr(node, max_value_length, max_length)
        else:
            node.text = " ".join((node.text or "").split()[:max_length])
    tree_repr = etree.tostring(tree, encoding="unicode")
    tree_repr = tree_repr.replace('"', " ")
    tree_repr = tree_repr.replace("meta= ", "").replace("id= ", "id=").replace(" >", ">")
    tree_repr = re.sub(r"<text>(.*?)</text>", r"\1", tree_repr)
    for k, v in HTML_ESCAPES:
        tree_repr = tree_repr.replace(k, v)
    return re.sub(r"\s+", " ", tree_repr).strip()
