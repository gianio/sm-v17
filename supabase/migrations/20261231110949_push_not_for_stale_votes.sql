-- «Stimmt nicht mehr» (report_reactions.type 'stale') is announced to nobody.
--
-- push_hook() hands push-notify the report and the person, not the kind of
-- vote, and the deployed function words every reaction as a like: the author
-- would read «❤️ … gefällt dein Beitrag» for a vote against the report.
create or replace trigger push_reaction after insert on public.report_reactions
  for each row when (new.type is distinct from 'stale')
  execute function public.push_hook();
