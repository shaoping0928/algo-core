"""Bounded operand selection for repeated rule discovery."""


def select_operands(ranked, width, turn, *, protected=()):
    """Keep priority operands and rotate pairs of lower-ranked blocks.

    Turn zero takes the highest ranks after reserving protected slots.
    With stable ranks and two free slots, every pair eventually shares
    a turn. A single free slot visits one operand at a time. The caller
    owns the discovery clock, so evaluating a forecast cannot advance it.
    """
    if type(width) is not int or width < 1 or type(turn) is not int or turn < 0:
        raise ValueError("expected positive width and nonnegative turn")
    order = dict.fromkeys(ranked)
    if len(order) <= width:
        return list(order)

    priorities = dict.fromkeys(key for key in protected if key in order)
    chosen = set(list(priorities)[:width])
    pool = [key for key in order if key not in chosen]
    free = width - len(chosen)
    if free == 1:
        chosen.add(pool[turn % len(pool)])
    elif free >= 2:
        # Split the budget roughly equally between the head and two
        # rotating blocks. Start with adjacent blocks, then increase the
        # distance around the ring, covering each unordered pair once.
        size = max(1, (free + 1) // 3)
        head = free - 2 * size
        chosen.update(pool[:head])
        blocks = (len(pool) - head + size - 1) // size
        period = blocks * (blocks - 1) // 2
        shift, first = divmod(turn % period, blocks)
        for index in (first, (first + 1 + shift) % blocks):
            start = head + index * size
            chosen.update(pool[start:start + size])
        # A short final block leaves room for another high rank.
        for key in pool:
            if len(chosen) == width:
                break
            chosen.add(key)
    return [key for key in order if key in chosen]
