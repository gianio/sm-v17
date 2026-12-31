"""Blocking: who sees, writes and learns what across a block; which votes are announced.

Runs the repo's own migrations on a throwaway PostgreSQL (the one GitHub's
runners bring along) and asks as different people. Skipped where no
PostgreSQL is installed. No network, nothing of the live project is touched.

    python tools/test_user_blocks.py
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIG = ROOT / "supabase" / "migrations"
BLOCKS = MIG / "20261231103730_user_blocks.sql"
# in the repo, not on the live database (31.12.2026)
NOT_APPLIED = ("20261030000000", "20261031010000", "20261031020000", "20261101000000",
               "20261102000000", "20261230200844")

# what a Supabase project brings along, reduced to what the migrations touch
STUBS = r"""
create role anon nologin; create role authenticated nologin;
create role service_role nologin bypassrls;
create schema auth; create schema storage; create schema extensions;
create schema net; create schema vault; create schema cron;
grant usage on schema public, auth, extensions, storage to anon, authenticated, service_role;
create table auth.users(id uuid primary key default gen_random_uuid(), email text, phone text,
  raw_user_meta_data jsonb default '{}', email_confirmed_at timestamptz,
  created_at timestamptz default now(), last_sign_in_at timestamptz);
create function auth.uid() returns uuid language sql stable as
  $$ select nullif(nullif(current_setting('request.jwt.claims', true), '')::jsonb->>'sub', '')::uuid $$;
create function auth.role() returns text language sql stable as
  $$ select coalesce(nullif(current_setting('request.jwt.claims', true), '')::jsonb->>'role', '') $$;
create table storage.buckets(id text primary key, name text, public boolean,
  file_size_limit bigint, allowed_mime_types text[]);
create table storage.objects(id uuid default gen_random_uuid(), bucket_id text, name text, owner uuid);
create function storage.foldername(name text) returns text[] language sql as
  $$ select string_to_array(name, '/') $$;
create extension pgcrypto with schema extensions;
create table net.calls(id bigserial, body jsonb);
create function net.http_post(url text, body jsonb default '{}', params jsonb default '{}',
  headers jsonb default '{}', timeout_milliseconds int default 1000)
  returns bigint language sql as $$ insert into net.calls(body) values (body) returning id $$;
create table vault.secrets(name text, secret text);
create view vault.decrypted_secrets as select name, secret as decrypted_secret from vault.secrets;
create function vault.create_secret(s text, n text) returns uuid language sql as
  $$ insert into vault.secrets values (n, s); select gen_random_uuid() $$;
create table cron.job(jobid serial, jobname text, schedule text, command text);
create function cron.schedule(n text, s text, c text) returns bigint language sql as
  $$ insert into cron.job(jobname, schedule, command) values (n, s, c); select 1::bigint $$;
create function cron.unschedule(n text) returns boolean language sql as
  $$ delete from cron.job where jobname = n; select true $$;
create function cron.unschedule(j int) returns boolean language sql as
  $$ delete from cron.job where jobid = j; select true $$;
create function public.rls_auto_enable() returns event_trigger language plpgsql as $$ begin end $$;
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
alter default privileges in schema public grant all on functions to anon, authenticated, service_role;
alter default privileges in schema public grant all on sequences to anon, authenticated, service_role;
create publication supabase_realtime;
"""

ANNA, BEA, CLEO, DORA = ("a%07d-0000-4000-8000-000000000000" % i for i in range(1, 5))
PA, PB, PC, PD = ("b%07d-0000-4000-8000-000000000000" % i for i in range(1, 5))
NAME = {ANNA: "anna", BEA: "bea", CLEO: "cleo", DORA: "dora"}

fails = 0


def check(name, ok, extra=""):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {extra}" if extra != "" and not ok else ""))
    fails += not ok


class Pg:
    def __init__(self, bindir):
        self.bin = bindir
        self.dir = Path(tempfile.mkdtemp(prefix="pgtest-", dir="/tmp"))
        self.pre = []
        if os.geteuid() == 0:                       # postgres refuses to run as root
            shutil.chown(self.dir, "postgres")
            self.pre = ["runuser", "-u", "postgres", "--"]
        self._sh("initdb", "-D", f"{self.dir}/d", "-A", "trust", "-U", "postgres", "--locale=C", "-E", "UTF8")
        self._sh("pg_ctl", "-D", f"{self.dir}/d", "-l", f"{self.dir}/log", "-w", "-o",
                 f"-c listen_addresses='' -c unix_socket_directories={self.dir} -c fsync=off", "start")

    def _sh(self, tool, *args):
        subprocess.run([*self.pre, f"{self.bin}/{tool}", *args], check=True, cwd="/tmp",
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self):
        try:
            self._sh("pg_ctl", "-D", f"{self.dir}/d", "-m", "immediate", "stop")
        finally:
            shutil.rmtree(self.dir, ignore_errors=True)

    def sql(self, text):
        """(ok, rows as lists of text, error)"""
        p = subprocess.run([f"{self.bin}/psql", "-h", str(self.dir), "-U", "postgres", "-X", "-q", "-A", "-t",
                            "-F", "|", "-v", "ON_ERROR_STOP=1"], input=text, text=True, capture_output=True)
        rows = [r.split("|") for r in p.stdout.splitlines() if r]
        return p.returncode == 0, rows, p.stderr.strip()

    def must(self, text):
        ok, rows, err = self.sql(text)
        if not ok:
            raise SystemExit(f"setup failed: {err}")
        return rows

    def as_(self, uid, text):
        """as this person through the API (uid None: signed out)"""
        role = "authenticated" if uid else "anon"
        claims = json.dumps({"role": role, **({"sub": uid} if uid else {})})
        return self.sql(f"set request.jwt.claims = '{claims}'; set role {role};\n{text}")


def portable(sql):
    """the migrations without PostGIS and the hosted extensions"""
    sql = re.sub(r"create extension if not exists (postgis|pg_net|pg_cron|supabase_vault)[^;]*;", "", sql, flags=re.I)
    sql = re.sub(r"geography\(point, 4326\)", "text", sql, flags=re.I)
    sql = re.sub(r"st_asgeojson\(([a-z.]+)\)::json", r"to_json(\1)", sql, flags=re.I)
    return re.sub(r"using gist ?\(location\)", "(location)", sql, flags=re.I)


def main():
    bins = [b for b in glob.glob("/usr/lib/postgresql/*/bin") if os.path.exists(b + "/initdb")]
    if not bins:
        print("skipped: no PostgreSQL on this machine")
        return 0
    pg = Pg(max(bins, key=lambda b: int(re.search(r"postgresql/(\d+)", b).group(1))))
    try:
        run(pg)
    finally:
        pg.stop()
    print("\nall checks passed" if not fails else f"\n{fails} check(s) failed")
    return 1 if fails else 0


def run(pg):
    pg.must(STUBS)
    for f in sorted(MIG.glob("*.sql")):
        if not f.name.startswith(NOT_APPLIED) and f != BLOCKS:
            pg.must(portable(f.read_text()))
    people = "".join(f"insert into auth.users(id, email) values ('{u}', '{n}@example.org');"
                     f"insert into profiles(id, username, email) values ('{u}', '{n}', '{n}@example.org')"
                     f" on conflict (id) do update set username = '{n}';" for u, n in NAME.items())
    posts = "".join(f"insert into reports(id, user_id, location, primary_categories) values ('{p}', '{u}', 'x', '{{snow}}');"
                    for p, u in ((PA, ANNA), (PB, BEA), (PC, CLEO), (PD, DORA)))
    pg.must(people + posts + f"""
      insert into follows values ('{ANNA}', '{BEA}'), ('{BEA}', '{ANNA}'), ('{CLEO}', '{ANNA}');
      insert into report_comments(report_id, user_id, body) values
        ('{PC}', '{ANNA}', 'from anna'), ('{PC}', '{BEA}', 'from bea'), ('{PA}', '{CLEO}', 'on annas post');
      insert into report_reactions(report_id, user_id, type) values ('{PA}', '{CLEO}', 'like');
      insert into dm_threads(id, user_a, user_b) values ('{PA}', '{ANNA}', '{BEA}');""")

    def authors(uid):
        ok, rows, err = pg.as_(uid, "select p.username from reports r join profiles p on p.id = r.user_id order by 1")
        return "".join(r[0][0] for r in rows) if ok else err

    def notes(uid):
        ok, rows, err = pg.as_(uid, "select body from report_comments order by 1")
        return [r[0] for r in rows] if ok else err

    def can(uid, text):
        ok, rows, _ = pg.as_(uid, text)
        return ok

    print("which votes push-notify hears of")
    pg.must("delete from net.calls")
    for kind, n in (("stale", 0), ("like", 1), ("helpful", 2)):
        ok = can(DORA, f"insert into report_reactions(report_id, user_id, type) values ('{PC}', '{DORA}', '{kind}')")
        check(f"{kind}: stored, announced{'' if n else ' to nobody'}",
              ok and pg.must("select count(*) from net.calls") == [[str(n)]])
    pg.must(f"delete from report_reactions where user_id = '{DORA}'")

    print("before the block")
    check("everyone sees every post", [authors(u) for u in (ANNA, BEA, None)] == ["abcd"] * 3)
    pg.must(portable(BLOCKS.read_text()))
    check("the migration alone changes nothing", [authors(u) for u in (ANNA, BEA, None)] == ["abcd"] * 3
          and len(notes(BEA)) == 3)
    pg.must(portable(BLOCKS.read_text()))
    check("it can run twice", True)

    print("anna blocks bea")
    check("anna can block", can(ANNA, f"insert into user_blocks(blocker, blocked) values ('{ANNA}', '{BEA}')"))
    check("neither sees the other's posts", (authors(ANNA), authors(BEA)) == ("acd", "bcd"), (authors(ANNA), authors(BEA)))
    check("others and signed-out visitors see both", (authors(CLEO), authors(None)) == ("abcd", "abcd"))
    check("comments hide both ways, also those on a hidden post",
          (notes(ANNA), notes(BEA)) == (["from anna", "on annas post"], ["from bea"]), (notes(ANNA), notes(BEA)))
    check("others keep all comments", len(notes(CLEO)) == 3)
    ok, rows, _ = pg.as_(BEA, "select count(*) from report_reactions")
    check("confirmations of a hidden post are hidden too", ok and rows == [["0"]], rows)
    for me, other in ((BEA, PA), (ANNA, PB)):
        n = NAME[me]
        check(f"{n} cannot comment on the other's post",
              not can(me, f"insert into report_comments(report_id, user_id, body) values ('{other}', '{me}', 'x')"))
        check(f"{n} cannot confirm the other's post, nor vote against it",
              not can(me, f"insert into report_reactions(report_id, user_id, type) values ('{other}', '{me}', 'like')")
              and not can(me, f"insert into report_reactions(report_id, user_id, type) values ('{other}', '{me}', 'stale')"))
        check(f"{n} can still comment and confirm elsewhere",
              can(me, f"insert into report_comments(report_id, user_id, body) values ('{PD}', '{me}', 'x');"
                      f"insert into report_reactions(report_id, user_id, type) values ('{PD}', '{me}', 'like')"))
    check("the follows between them end, others stay",
          pg.must("select follower_id, following_id from follows") == [[CLEO, ANNA]])
    check("no new follow across the block",
          not can(BEA, f"insert into follows(follower_id, following_id) values ('{BEA}', '{ANNA}')")
          and not can(ANNA, f"insert into follows(follower_id, following_id) values ('{ANNA}', '{BEA}')")
          and can(BEA, f"insert into follows(follower_id, following_id) values ('{BEA}', '{CLEO}')"))
    check("no message in the old conversation, either way",
          not any(can(u, f"insert into dm_messages(thread_id, sender_id, body) values ('{PA}', '{u}', 'x')") for u in (ANNA, BEA)))
    pg.must("delete from dm_threads")
    check("no new conversation", not can(BEA, f"select dm_open_thread('{ANNA}')") and not can(ANNA, f"select dm_open_thread('{BEA}')"))
    check("messages to others work", can(BEA, f"""select dm_open_thread('{CLEO}');
          insert into dm_messages(thread_id, sender_id, body) select id, '{BEA}', 'x' from dm_threads"""))

    print("what bea can learn or change")
    seen = {n: pg.as_(u, "select blocker, blocked from user_blocks")[1] for u, n in NAME.items()}
    check("only anna sees the row", seen == {"anna": [[ANNA, BEA]], "bea": [], "cleo": [], "dora": []}, seen)
    check("signed out: no access at all", not can(None, "select * from user_blocks"))
    err = pg.as_(BEA, f"select dm_open_thread('{ANNA}')")[2]
    check("the refusal does not say why", "block" not in err.split("\n")[0].lower(), err)
    check("the list of blocks is not callable over the API",
          pg.must("select count(*) from pg_proc p join pg_namespace n on n.oid = p.pronamespace"
                  " where n.nspname = 'public' and p.proname ~ 'block'") == [["0"]])
    check("nobody blocks in someone else's name",
          not can(BEA, f"insert into user_blocks(blocker, blocked) values ('{CLEO}', '{ANNA}')"))
    can(BEA, f"delete from user_blocks where blocked = '{BEA}'")
    check("bea cannot lift it", authors(BEA) == "bcd")
    check("nobody blocks themselves", not can(CLEO, f"insert into user_blocks(blocker, blocked) values ('{CLEO}', '{CLEO}')"))

    print("beside the visibility rules")
    pg.must(f"update profiles set visibility = 'me' where id = '{DORA}'")
    check("test phase: a private profile stays open to others", authors(CLEO) == "abcd")
    pg.must("update feed_open set open = false")
    check("feed closed: private is private, the block holds", (authors(CLEO), authors(BEA)) == ("abc", "bc"),
          (authors(CLEO), authors(BEA)))
    pg.must("update feed_open set open = true")

    print("lifting the block, deleting an account")
    check("anna lifts it", can(ANNA, f"delete from user_blocks where blocker = '{ANNA}' and blocked = '{BEA}'")
          and (authors(ANNA), authors(BEA)) == ("abcd", "abcd"))
    check("writing works again", can(BEA, f"insert into report_comments(report_id, user_id, body) values ('{PA}', '{BEA}', 'x')")
          and can(BEA, f"select dm_open_thread('{ANNA}')"))
    can(ANNA, f"insert into user_blocks(blocker, blocked) values ('{ANNA}', '{BEA}')")
    pg.must(f"delete from auth.users where id = '{BEA}'")
    check("a deleted account takes its blocks along", pg.must("select count(*) from user_blocks") == [["0"]])


if __name__ == "__main__":
    sys.exit(main())
