from collections import  defaultdict


def block_key(path,depth):
    parts=path.strip("/").split("/")
    return "/".join(parts[:depth]) if len(parts) >depth else "<root>"

def signature(item):
    return tuple(r["op_type"] for r in item)

def group_blocks(records,depth=1):
    blocks=defaultdict(list)
    for r in records:
        blocks[block_key(r["path"],depth)].append(r)
    return blocks

def find_repeats(blocks):
    by_sig=defaultdict(list)
    for k,item in blocks.items():
        by_sig[signature(item)].append(k)
    return by_sig