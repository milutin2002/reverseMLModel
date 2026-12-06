from collections import  defaultdict


def block_key(path,depth):
    parts=path.strip("/").split("/")
    # last part is the op itself; nodes shallower than depth go to their parent block
    return "/".join(parts[:min(depth, len(parts) - 1)]) or "<root>"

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