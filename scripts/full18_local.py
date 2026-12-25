"""Rebuild local frontiers using ArchLab 2.7.2 localization contracts."""
import multiprocessing
import independent_layer0 as local

local.out = local.root / 'full18'
local.out.mkdir(exist_ok=True)
if __name__ == '__main__':
    with multiprocessing.get_context('fork').Pool(8) as pool:
        list(pool.imap_unordered(local.build, range(len(local.names))))
