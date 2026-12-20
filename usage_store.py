"""Atomic per-user daily admission and minimal processing audit for the bot."""
from datetime import date, datetime, timedelta, timezone
from contextlib import closing
from pathlib import Path
import sqlite3

# Moscow has been UTC+03:00 since 2014. Avoid a tzdata dependency on Windows.
MOSCOW = timezone(timedelta(hours=3), 'Europe/Moscow')


def _when(now=None):
    value = now if now is not None else datetime.now(timezone.utc)
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError('now must be timezone-aware')
    return value.astimezone(timezone.utc), value.astimezone(MOSCOW).date().isoformat()


def _identity(user_id, username):
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError('invalid Telegram user id')
    if username is not None and not isinstance(username, str):
        raise ValueError('invalid Telegram username')
    return user_id, (username or '').strip().lstrip('@')[:64] or None


def active_operations(path):
    """Count queued/running admissions across all days without creating a DB.

    An existing database that cannot be read raises an error, allowing a
    controlled restart to keep the current process rather than guess idle.
    """
    path=Path(path)
    if not path.exists():return 0
    uri=path.resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri,uri=True,timeout=5)) as db:
        return int(db.execute("SELECT COUNT(*) FROM operations WHERE status='started'").fetchone()[0])


class UsageStore:
    def __init__(self, path, owner_id, limit=10):
        self.path = Path(path)
        self.owner_id, _ = _identity(owner_id, None)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError('invalid daily limit')
        self.limit = limit
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY, username TEXT,
                    first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS exemptions (
                    name TEXT PRIMARY KEY, user_id INTEGER NOT NULL UNIQUE,
                    bound_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS operations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(user_id),
                    request_key TEXT NOT NULL, kind TEXT NOT NULL, day TEXT NOT NULL,
                    status TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
                    unlimited INTEGER NOT NULL,
                    UNIQUE(user_id, request_key)
                );
                CREATE INDEX IF NOT EXISTS operations_user_day ON operations(user_id, day);
            ''')

    def _connect(self):
        db = sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA busy_timeout=30000')
        return db

    def _observe(self, db, user_id, username, stamp):
        db.execute('''INSERT INTO users(user_id,username,first_seen,last_seen) VALUES(?,?,?,?)
                   ON CONFLICT(user_id) DO UPDATE SET username=excluded.username,last_seen=excluded.last_seen''',
                   (user_id, username, stamp, stamp))
        if username and username.casefold() == 'fleur_roar' and user_id != self.owner_id:
            # Bind once; a later account acquiring the same username does not
            # silently receive the original person's exemption.
            db.execute('INSERT OR IGNORE INTO exemptions(name,user_id,bound_at) VALUES(?,?,?)',
                       ('fleur_roar', user_id, stamp))
        return user_id == self.owner_id or bool(db.execute(
            'SELECT 1 FROM exemptions WHERE name=? AND user_id=?', ('fleur_roar', user_id)).fetchone())

    def observe(self, user_id, username, now=None):
        user_id, username = _identity(user_id, username)
        moment, _ = _when(now)
        with closing(self._connect()) as db:
            db.execute('BEGIN IMMEDIATE')
            unlimited = self._observe(db, user_id, username, moment.isoformat())
            db.commit()
        return {'user_id': user_id, 'unlimited': unlimited}

    def reserve(self, user_id, username, request_key, kind, now=None):
        user_id, username = _identity(user_id, username)
        if not isinstance(request_key, str) or not request_key or len(request_key) > 160:
            raise ValueError('invalid request key')
        if not isinstance(kind, str) or not kind or len(kind) > 64:
            raise ValueError('invalid operation kind')
        moment, day = _when(now)
        with closing(self._connect()) as db:
            db.execute('BEGIN IMMEDIATE')
            unlimited = self._observe(db, user_id, username, moment.isoformat())
            previous = db.execute('SELECT id,day,status,unlimited FROM operations WHERE user_id=? AND request_key=?',
                                  (user_id, request_key)).fetchone()
            if previous:
                db.commit()
                return {'accepted':False,'duplicate':True,'reservation_id':previous['id'],
                        'remaining':None,'warning':False,'unlimited':bool(previous['unlimited']),
                        'day':previous['day'],'status':previous['status']}
            count = db.execute('SELECT COUNT(*) AS n FROM operations WHERE user_id=? AND day=?',
                               (user_id, day)).fetchone()['n']
            if not unlimited and count >= self.limit:
                db.commit()
                return {'accepted':False,'duplicate':False,'reservation_id':None,'remaining':0,
                        'warning':False,'unlimited':False,'day':day,'status':'limit_reached'}
            cursor = db.execute('''INSERT INTO operations(user_id,request_key,kind,day,status,started_at,unlimited)
                                 VALUES(?,?,?,?,?,?,?)''',
                                (user_id,request_key,kind,day,'started',moment.isoformat(),int(unlimited)))
            remaining = None if unlimited else self.limit-count-1
            db.commit()
            return {'accepted':True,'duplicate':False,'reservation_id':cursor.lastrowid,
                    'remaining':remaining,'warning':remaining==3,'unlimited':unlimited,
                    'day':day,'status':'started'}

    def finish(self, reservation_id, status, now=None):
        if status not in ('succeeded','failed'):
            raise ValueError('invalid terminal status')
        moment, _ = _when(now)
        with closing(self._connect()) as db:
            db.execute('BEGIN IMMEDIATE')
            cursor = db.execute('UPDATE operations SET status=?, finished_at=? WHERE id=? AND status=?',
                                (status,moment.isoformat(),reservation_id,'started'))
            db.commit()
            return cursor.rowcount == 1

    def recover_interrupted(self, now=None):
        """Run once after acquiring the singleton process lock at startup.

        A previous process may have crashed after admission, so its work is
        unknown, not a success or a provider error; the admission still counts.
        Calling this while a different worker is processing would be unsafe.
        """
        moment, _ = _when(now)
        with closing(self._connect()) as db:
            db.execute('BEGIN IMMEDIATE')
            cursor = db.execute("UPDATE operations SET status='interrupted', finished_at=? WHERE status='started'",
                                (moment.isoformat(),))
            count = cursor.rowcount
            db.commit()
        return count

    def summary(self, day=None):
        if day is None:
            _, day = _when()
        with closing(self._connect()) as db:
            users = db.execute('SELECT COUNT(*) n FROM users').fetchone()['n']
            totals = {r['status']:r['n'] for r in db.execute(
                'SELECT status, COUNT(*) n FROM operations WHERE day=? GROUP BY status',(day,))}
        return {'day':day,'users':users,'started':totals.get('started',0),
                'succeeded':totals.get('succeeded',0),'failed':totals.get('failed',0),
                'interrupted':totals.get('interrupted',0)}

    def users_summary(self, day=None, limit=20):
        """Owner-facing bounded per-user counts; no user-supplied SQL fragments."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError('limit must be between 1 and 100')
        if day is None:
            _, day = _when()
        if not isinstance(day, str):
            raise ValueError('day must be an ISO date')
        try:
            parsed = date.fromisoformat(day)
        except ValueError as exc:
            raise ValueError('day must be an ISO date') from exc
        if parsed.isoformat() != day:
            raise ValueError('day must be an ISO date')
        with closing(self._connect()) as db:
            rows = db.execute('''
                SELECT u.user_id, u.username, COUNT(o.id) AS operations,
                       CASE WHEN u.user_id=? OR e.user_id IS NOT NULL THEN 1 ELSE 0 END AS unlimited
                FROM users AS u
                LEFT JOIN operations AS o ON o.user_id=u.user_id AND o.day=?
                LEFT JOIN exemptions AS e ON e.name='fleur_roar' AND e.user_id=u.user_id
                GROUP BY u.user_id,u.username,e.user_id
                ORDER BY u.last_seen DESC,u.user_id ASC LIMIT ?
            ''', (self.owner_id, day, limit)).fetchall()
        return [{'user_id':row['user_id'],'username':row['username'],
                 'operations':row['operations'],'unlimited':bool(row['unlimited'])} for row in rows]
