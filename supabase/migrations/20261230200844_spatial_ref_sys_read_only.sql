-- public.spatial_ref_sys is PostGIS's table of coordinate systems. It belongs
-- to supabase_admin, so RLS cannot be enabled ("must be owner of table") and
-- the grants to anon and authenticated cannot be revoked by postgres. With the
-- public key anyone could delete or change its rows. postgres does hold the
-- TRIGGER privilege: this refuses writes through the Data API, reads stay.
--
-- The Security Advisor keeps reporting rls_disabled_in_public for this table;
-- only moving PostGIS out of the public schema (Supabase Support) clears that.
--
-- Undo: drop function public.spatial_ref_sys_read_only() cascade;
create or replace function public.spatial_ref_sys_read_only()
returns trigger
language plpgsql
set search_path = ''
as $f$
begin
  if current_user in ('anon', 'authenticated') then
    raise exception 'spatial_ref_sys is read-only' using errcode = '42501';
  end if;
  return null;
end
$f$;

do $$
begin
  if not exists (select 1 from pg_trigger
                  where tgrelid = 'public.spatial_ref_sys'::regclass
                    and tgname = 'spatial_ref_sys_read_only') then
    create trigger spatial_ref_sys_read_only
      before insert or update or delete or truncate on public.spatial_ref_sys
      for each statement execute function public.spatial_ref_sys_read_only();
  end if;
end $$;
