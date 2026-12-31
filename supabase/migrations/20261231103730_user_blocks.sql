-- Blocking (App Store guideline 1.2: an app with user content must let people
-- block abusive users).
--
-- Replaces 20261031000000_user_blocks.sql, which was never applied: it
-- redefined report_author_visible() and would have undone the test phase's
-- feed_open rule of 20261206000000 along the way.
--
-- * user_blocks holds who blocked whom; each person sees and edits only the
--   rows they made, so a blocked person never learns about the block.
-- * A block works both ways: neither side sees the other's posts or comments
--   any more, can comment on them, confirm or like them, follow the other or
--   write to them; the follows between the two end.
-- * The rules are RESTRICTIVE policies beside the visibility rules: they hold
--   whatever those say (feed_open, «Nur Freunde»), and a later change there
--   cannot lose the block.
-- * Reporting stays separate (report_flags, user_flags): blocking hides, a
--   report asks the owner to act.

create table if not exists public.user_blocks (
  blocker uuid not null references public.profiles(id) on delete cascade,
  blocked uuid not null references public.profiles(id) on delete cascade,
  created_at timestamptz not null default now(),
  primary key (blocker, blocked),
  constraint user_blocks_not_self check (blocker <> blocked)
);
create index if not exists user_blocks_blocked on public.user_blocks (blocked);
alter table public.user_blocks enable row level security;
revoke all on public.user_blocks from anon, authenticated;
grant select, insert, delete on public.user_blocks to authenticated;

drop policy if exists user_blocks_read_own on public.user_blocks;
create policy user_blocks_read_own on public.user_blocks
  for select to authenticated using (blocker = (select auth.uid()));
drop policy if exists user_blocks_insert_own on public.user_blocks;
create policy user_blocks_insert_own on public.user_blocks
  for insert to authenticated with check (blocker = (select auth.uid()));
drop policy if exists user_blocks_delete_own on public.user_blocks;
create policy user_blocks_delete_own on public.user_blocks
  for delete to authenticated using (blocker = (select auth.uid()));

drop trigger if exists rl_user_blocks on public.user_blocks;
create trigger rl_user_blocks before insert on public.user_blocks
  for each row execute function public.rate_limit('blocker', '100', '1 day');

-- Everyone on the other side of a block with the signed-in person, whoever
-- made it. Kept out of the schemas the API serves: callable as an rpc, it
-- would tell a blocked person about the block.
create schema if not exists private;
revoke all on schema private from public;
grant usage on schema private to authenticated;

create or replace function private.block_partners() returns setof uuid
  language sql stable security definer set search_path = ''
as $$
  select b.blocked from public.user_blocks b where b.blocker = (select auth.uid())
  union all
  select b.blocker from public.user_blocks b where b.blocked = (select auth.uid())
$$;
revoke execute on function private.block_partners() from public;
grant execute on function private.block_partners() to authenticated;

-- posts and comments: not from the other side of a block. array(select ...)
-- runs once per query, not once per row. The comments and reactions ON a
-- hidden post go with it (their own read policies ask for the post).
drop policy if exists reports_no_block on public.reports;
create policy reports_no_block on public.reports as restrictive
  for select to authenticated
  using (user_id <> all (array(select private.block_partners())));

drop policy if exists comments_no_block on public.report_comments;
create policy comments_no_block on public.report_comments as restrictive
  for select to authenticated
  using (coalesce(user_id <> all (array(select private.block_partners())), true));

-- comment on, confirm or like only a post you can see
drop policy if exists comments_on_visible on public.report_comments;
create policy comments_on_visible on public.report_comments as restrictive
  for insert to authenticated
  with check (exists (select 1 from public.reports r where r.id = report_comments.report_id));

drop policy if exists reactions_on_visible on public.report_reactions;
create policy reactions_on_visible on public.report_reactions as restrictive
  for insert to authenticated
  with check (exists (select 1 from public.reports r where r.id = report_reactions.report_id));

-- no new follow across a block ...
drop policy if exists follows_no_block on public.follows;
create policy follows_no_block on public.follows as restrictive
  for insert to authenticated
  with check (following_id <> all (array(select private.block_partners())));

-- ... and the existing ones end, in both directions (nobody may delete the
-- other person's follow row under RLS, hence definer rights)
create or replace function private.block_unfollow() returns trigger
  language plpgsql security definer set search_path = ''
as $$
begin
  delete from public.follows
   where (follower_id = new.blocker and following_id = new.blocked)
      or (follower_id = new.blocked and following_id = new.blocker);
  return null;
end $$;
revoke execute on function private.block_unfollow() from public;
drop trigger if exists user_blocks_unfollow on public.user_blocks;
create trigger user_blocks_unfollow after insert on public.user_blocks
  for each row execute function private.block_unfollow();

-- messages: no new conversation and no new message across a block. A trigger,
-- because dm_open_thread() writes with definer rights, past the policies.
create or replace function private.dm_block_guard() returns trigger
  language plpgsql security definer set search_path = ''
as $$
declare a uuid; b uuid;
begin
  if (select auth.uid()) is null then return new; end if;   -- not a person writing
  if tg_table_name = 'dm_threads' then
    a := new.user_a; b := new.user_b;
  else
    select t.user_a, t.user_b into a, b from public.dm_threads t where t.id = new.thread_id;
  end if;
  if exists (select 1 from public.user_blocks x
             where (x.blocker = a and x.blocked = b) or (x.blocker = b and x.blocked = a)) then
    raise exception 'message not possible' using errcode = 'insufficient_privilege';
  end if;
  return new;
end $$;
revoke execute on function private.dm_block_guard() from public;
drop trigger if exists dm_threads_block on public.dm_threads;
create trigger dm_threads_block before insert on public.dm_threads
  for each row execute function private.dm_block_guard();
drop trigger if exists dm_messages_block on public.dm_messages;
create trigger dm_messages_block before insert on public.dm_messages
  for each row execute function private.dm_block_guard();
