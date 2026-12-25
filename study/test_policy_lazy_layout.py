"""Cold open / lazy physical address contracts for unchanged policy-lossless-1."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import numpy as np
from . import compact, policy_archive
from .test_policy_archive_pipeline import public_spool

class LazyLayout(TestCase):
    def test_all_49_banks_and_rows_equal_eager_physical_layout(self):
        with TemporaryDirectory() as root:
            root=Path(root)
            frame=public_spool(root/"source",(16,24))
            game,tree=compact.geometry(frame)
            tree.layouts(game.masks,game.cards)
            pin=policy_archive.save_policy(frame,root/"source",root/"policy.rls",{})["manifestSha256"]
            with policy_archive.open_policy(root/"policy.rls",pin) as db:
                blocks=db._blocks
                self.assertEqual(blocks.layout_builds,0)
                self.assertEqual(db.page([],0)["metricsState"],"not-materialized")
                self.assertEqual(blocks.layout_builds,0)
                self.assertEqual(blocks.bases[-1],(tree.turn_cells+tree.river_cells))
                for group,card in enumerate(game.cards,1):
                    total,split,offsets,inv=tree.infos[group-1]
                    size,river,pitches=blocks.bank_counts[group-1]
                    self.assertEqual((size,river),(total,split))
                    # Independent brute blocker counts, every ordinal and seat.
                    for s,masks in enumerate(game.masks):
                        for ordinal,dead in enumerate(tree.layout_dead(game.cards,card)):
                            self.assertEqual(pitches[s][ordinal],sum(not h&dead for h in masks))
                    for seat,slot,ordinal,arity,_ in tree.dec:
                        expected,packed=offsets[seat][2*slot:2*slot+2]
                        ord_,pitch=divmod(packed,65536)
                        self.assertEqual(ordinal,ord_)
                        local,n,inverse=blocks._policy_address(group,seat,slot)
                        self.assertEqual((local,n),(expected,pitch))
                        w=game.widths[seat]
                        np.testing.assert_array_equal(inverse,np.asarray(inv[seat][ordinal*w:(ordinal+1)*w]))
                    self.assertLessEqual(blocks.layout_cache_bytes,policy_archive.MAX_LAYOUT_CACHE_BYTES)
                    self.assertLessEqual(len(blocks.layout_cache),policy_archive.MAX_LAYOUT_CACHE_GROUPS)
                self.assertEqual(blocks.layout_builds,49)
                self.assertTrue(db.verify())

    def test_oversized_layout_uses_single_row_without_cache(self):
        with TemporaryDirectory() as root:
            root=Path(root)
            frame=public_spool(root/"source",(8,12))
            pin=policy_archive.save_policy(frame,root/"source",root/"policy.rls",{})["manifestSha256"]
            path=[0,0,"2c",0,0,"3c"]
            with policy_archive.open_policy(root/"policy.rls",pin) as eager:
                expected=eager.page(path,0)
            with mock.patch.object(policy_archive,"MAX_LAYOUT_CACHE_BYTES",1),policy_archive.open_policy(root/"policy.rls",pin) as bounded:
                self.assertEqual(expected,bounded.page(path,0))
                self.assertFalse(bounded._blocks.layout_cache)
                self.assertEqual(bounded._blocks.layout_builds,0)
                self.assertEqual(bounded._blocks.layout_cache_bytes,0)

    def test_page_does_not_recount_opponent_mass_for_same_response(self):
        with TemporaryDirectory() as root:
            root=Path(root)
            frame=public_spool(root/"source",(8,12))
            pin=policy_archive.save_policy(frame,root/"source",root/"policy.rls",{})["manifestSha256"]
            with policy_archive.open_policy(root/"policy.rls",pin) as db:
                # Report needs both seats once, and must not recount selected seat.
                with mock.patch("study.policy_archive._opponents",wraps=policy_archive._opponents) as calls:
                    a=db.page([],1)
                    self.assertEqual(calls.call_count,2)
                b=db.summary([])
                self.assertEqual({k:a[k] for k in b},b)
                self.assertEqual(a["ev"],[None,None])
