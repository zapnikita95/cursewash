from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from usage_store import UsageStore, active_operations


class UsageStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'usage.sqlite3'
        self.store = UsageStore(self.path, owner_id=100)
        self.now = datetime(2026, 12, 19, 20, 59, tzinfo=timezone.utc)

    def test_active_operations_counts_queued_jobs_across_midnight(self):
        missed=self.path.parent/'missing.sqlite3'
        self.assertEqual(active_operations(missed),0)
        self.assertFalse(missed.exists())
        one=self.store.reserve(1,'alice','old','animation',self.now)
        two=self.store.reserve(2,'bob','new','sticker',self.now+timedelta(minutes=1))
        self.assertEqual(active_operations(self.path),2)
        self.store.finish(one['reservation_id'],'succeeded',self.now+timedelta(minutes=2))
        self.assertEqual(active_operations(self.path),1)
        self.store.finish(two['reservation_id'],'failed',self.now+timedelta(minutes=2))
        self.assertEqual(active_operations(self.path),0)

    def test_limit_warning_and_independence(self):
        results = [self.store.reserve(1,'alice',str(i),'sticker',self.now) for i in range(10)]
        self.assertTrue(all(x['accepted'] for x in results))
        self.assertEqual([x['remaining'] for x in results],list(range(9,-1,-1)))
        self.assertEqual([i for i,x in enumerate(results) if x['warning']],[6])
        self.assertFalse(self.store.reserve(1,'alice','eleventh','photo',self.now)['accepted'])
        self.assertTrue(self.store.reserve(2,'bob','first','pack',self.now)['accepted'])

    def test_midnight_is_moscow_and_store_persists(self):
        for i in range(10): self.store.reserve(1,'alice',str(i),'video',self.now)
        restarted = UsageStore(self.path, owner_id=100)
        self.assertFalse(restarted.reserve(1,'alice','extra','video',self.now)['accepted'])
        next_day = restarted.reserve(1,'alice','next','video',self.now+timedelta(minutes=1))
        self.assertEqual(next_day['day'],'2026-12-20')
        self.assertEqual(next_day['remaining'],9)

    def test_owner_and_named_person_are_bound_to_stable_ids(self):
        for i in range(12):
            self.assertTrue(self.store.reserve(100,'owner',str(i),'photo',self.now)['unlimited'])
            self.assertTrue(self.store.reserve(200,'Fleur_Roar',str(i),'photo',self.now)['unlimited'])
        renamed=self.store.reserve(200,'new_name','another','photo',self.now)
        self.assertTrue(renamed['unlimited'])
        other=self.store.reserve(201,'fleur_roar','another','photo',self.now)
        self.assertFalse(other['unlimited'])
        self.assertEqual(other['remaining'],9)

    def test_parallel_requests_cannot_exceed_limit(self):
        with ThreadPoolExecutor(max_workers=20) as pool:
            results=list(pool.map(lambda i:self.store.reserve(1,'alice',str(i),'sticker',self.now),range(35)))
        self.assertEqual(sum(r['accepted'] for r in results),10)
        self.assertEqual(sum(r['warning'] for r in results),1)

    def test_repeated_delivery_is_not_readmitted(self):
        with ThreadPoolExecutor(max_workers=10) as pool:
            results=list(pool.map(lambda _:self.store.reserve(1,'alice','chat:55','pack',self.now),range(10)))
        self.assertEqual(sum(r['accepted'] for r in results),1)
        self.assertEqual(sum(r['duplicate'] for r in results),9)
        self.assertEqual(len({r['reservation_id'] for r in results}),1)

    def test_outcomes_are_recorded_and_failures_still_count(self):
        a=self.store.reserve(1,'alice','1','photo',self.now)
        b=self.store.reserve(1,'alice','2','pack',self.now)
        self.assertTrue(self.store.finish(a['reservation_id'],'succeeded',self.now))
        self.assertTrue(self.store.finish(b['reservation_id'],'failed',self.now))
        self.assertFalse(self.store.finish(b['reservation_id'],'succeeded',self.now))
        self.assertEqual(self.store.reserve(1,'alice','3','photo',self.now)['remaining'],7)
        self.assertEqual(self.store.summary('2026-12-19'),
                         {'day':'2026-12-19','users':1,'started':1,'succeeded':1,'failed':1,'interrupted':0})

    def test_interrupted_recovery_is_idempotent_and_still_counts(self):
        a=self.store.reserve(1,'alice','one','photo',self.now)
        b=self.store.reserve(1,'alice','two','pack',self.now)
        self.store.finish(a['reservation_id'],'succeeded',self.now)
        self.assertEqual(self.store.recover_interrupted(self.now+timedelta(seconds=30)),1)
        self.assertEqual(self.store.recover_interrupted(self.now+timedelta(seconds=31)),0)
        summary=self.store.summary('2026-12-19')
        self.assertEqual((summary['succeeded'],summary['failed'],summary['started'],summary['interrupted']),(1,0,0,1))
        self.assertEqual(self.store.reserve(1,'alice','three','photo',self.now)['remaining'],7)
        self.assertFalse(self.store.finish(b['reservation_id'],'succeeded',self.now))

    def test_invalid_identity_does_not_create_usage(self):
        with self.assertRaises(ValueError):self.store.reserve(0,'alice','x','photo',self.now)
        with self.assertRaises(ValueError):self.store.reserve(1,'alice','','photo',self.now)
        with self.assertRaises(ValueError):self.store.reserve(1,'alice','x','photo',datetime.now())
        self.assertEqual(self.store.summary('2026-12-19')['users'],0)

    def test_owner_user_list_is_bounded_and_counts_only_requested_day(self):
        self.store.observe(100,'owner',self.now)
        self.store.reserve(200,'fleur_roar','a','pack',self.now)
        self.store.reserve(201,'alice','a','photo',self.now)
        self.store.reserve(201,'alice','b','photo',self.now)
        self.store.reserve(201,'alice','tomorrow','photo',self.now+timedelta(minutes=1))
        self.store.observe(200,'renamed',self.now+timedelta(seconds=30))
        rows=self.store.users_summary(day='2026-12-19')
        by_id={r['user_id']:r for r in rows}
        self.assertEqual(by_id[201],{'user_id':201,'username':'alice','operations':2,'unlimited':False})
        self.assertEqual(by_id[200],{'user_id':200,'username':'renamed','operations':1,'unlimited':True})
        self.assertEqual(by_id[100],{'user_id':100,'username':'owner','operations':0,'unlimited':True})
        self.assertEqual(len(self.store.users_summary(day='2026-12-19',limit=2)),2)
        for value in (0,-1,101,True,'20'):
            with self.subTest(value=value),self.assertRaises(ValueError):
                self.store.users_summary(day='2026-12-19',limit=value)
        for day in ('not-a-date','20261219','2026-99-99'):
            with self.subTest(day=day),self.assertRaises(ValueError):
                self.store.users_summary(day=day)


if __name__ == '__main__': unittest.main()
