"""
Server-side guards: the rules the LLM cannot talk its way around.

Single responsibility: deciding, in deterministic Python, whether
  * the customer's own message really chose a slot   (customer_chose_slot)
  * the customer's own message is a clear "yes"       (is_clear_confirmation)
  * a create_booking call may run at all              (guard_create_booking)

The system prompt asks the model to follow these rules; this module ENFORCES
them, so a confused or manipulated model still cannot book on its own.
"""

from __future__ import annotations

import re

from greenfield import booking
from greenfield.agent.session import BookingState, Session

# Words allowed in a confirmation message. A message counts as "yes" only if it
# has at least one strong yes-word and EVERY word is from this list, so
# "yes but change the time" or "no" or "not yet" are never treated as yes.
STRONG_YES = {"yes", "y", "yeah", "yep", "yup", "yes.", "sure", "ok", "okay", "confirm",
              "confirmed", "book", "proceed", "go", "correct", "absolutely", "definitely", "haan"}
YES_FILLER = {"please", "it", "ahead", "do", "that", "thats", "is", "fine", "the", "appointment",
              "booking", "all", "good", "looks", "sounds", "perfect", "great", "right", "thanks",
              "thank", "you", "and", "now", "me", "go", "ji", "sir", "maam"}

# Extra words for accepting the ONE slot that was offered: "I want to book this
# slot", "I'd like that one", "I'll take it". Same idea as above: a choice verb
# is required and every word must be from the lists, so "I don't want this slot"
# ("don", "t") or "I'd like a different time" never count.
CHOICE_VERBS = {"want", "like", "take", "choose", "pick", "select", "works", "work"}
CHOICE_FILLER = {"i", "id", "ill", "to", "would", "will", "this", "slot", "one", "time",
                 "lets", "let", "us", "we", "can", "for", "my", "car"}

# Words meaning "the first option you listed".
EARLIEST_WORDS = {"earliest", "first", "soonest"}


def is_clear_confirmation(message: str) -> bool:
    """Deterministic check that the customer's message is an unambiguous yes."""
    # "That's fine!" -> ["thats", "fine"] (apostrophes removed, punctuation ignored).
    words = re.findall(r"[a-z]+", message.lower().replace("'", ""))
    # Long messages are rarely a plain "yes"; treat them as not a confirmation.
    if not words or len(words) > 8:
        return False
    # At least one real yes-word, and no word outside the allowed list
    # (so "no", "but", "change", "wait" all make it NOT a confirmation).
    return any(w in STRONG_YES for w in words) and all(w in STRONG_YES | YES_FILLER for w in words)


def accepts_single_offer(message: str) -> bool:
    """A clear yes, or a short "I'll take this slot" style message (no other words)."""
    if is_clear_confirmation(message):
        return True
    words = re.findall(r"[a-z]+", message.lower().replace("'", ""))
    if not words or len(words) > 10:
        return False
    allowed = STRONG_YES | YES_FILLER | CHOICE_VERBS | CHOICE_FILLER
    return any(w in STRONG_YES | CHOICE_VERBS for w in words) and all(w in allowed for w in words)


def customer_chose_slot(session: Session, slot_id: str, message: str) -> bool:
    """True only if the customer's OWN message picks this slot.

    This stops the model from choosing a slot for the customer (for example
    silently taking the earliest one). Accepted ways of choosing:
      1. Naming the slot's day/date AND time:      "Thursday at 1 PM"
      2. Picking from the options listed earlier:  "the 1 PM one", "Friday works"
         (must match exactly one listed option)
      3. Right after options were listed:          "the earliest one", or "yes" /
         "I want to book this slot" when only one option was offered
      4. Changing only the time of the current booking: "make it 3:30 PM"
    """
    slot = booking.get_slot(slot_id)
    if slot is None:
        return False  # apply_draft_updates will report "no such slot"
    time_hit = booking.mentions_slot_time(message, slot)   # e.g. message says "1 PM"
    day_hit = booking.mentions_slot_day(message, slot)     # e.g. message says "Thursday"

    # Way 1: the message names both the day/date and the time of this slot.
    if time_hit and day_hit:
        return True

    # Ways 2 and 3 only apply to slots the customer was actually shown.
    if slot["id"] in session.offered_slot_ids:
        offered = [s for s in (booking.get_slot(i) for i in session.offered_slot_ids) if s]
        # Way 2: the time (or day) matches exactly ONE of the listed options.
        # If two options share that time/day, the reference is ambiguous.
        if time_hit and sum(booking.mentions_slot_time(message, s) for s in offered) == 1:
            return True
        if day_hit and sum(booking.mentions_slot_day(message, s) for s in offered) == 1:
            return True
        # Way 3: only right after the list was shown (previous turn), and only
        # if the message isn't a question ("what's the earliest?" is not a choice).
        just_listed = session.offered_turn == session.turn - 1 and "?" not in message
        words = set(re.findall(r"[a-z]+", message.lower()))
        # "the earliest one" -> must be the FIRST option in the list.
        if just_listed and words & EARLIEST_WORDS and session.offered_slot_ids[0] == slot["id"]:
            return True
        # "yes" / "I want this slot" -> only when there is ONE obvious option: exactly
        # one slot was listed, or the customer's own requested time was found free.
        single = session.offered_slot_ids if len(session.offered_slot_ids) == 1 else [session.proposed_slot_id]
        if just_listed and single == [slot["id"]] and accepts_single_offer(message):
            return True

    # Way 4: "make it 3:30 PM" -> same date as the current slot, new time.
    current = booking.get_slot(session.draft.slot_id) if session.draft.slot_id else None
    return bool(time_hit and current and current["date"] == slot["date"])


def arguments_match_draft(params, draft: booking.BookingDraft) -> bool:
    """The model may only book exactly what is in the validated draft.

    `params` is the validated BookingArgs of the create_booking call.
    """
    try:
        # Compare after the same cleaning the draft went through
        # (e.g. "+91 98765 43210" == "9876543210").
        return (
            booking.validate_name(params.customer_name) == draft.customer_name
            and booking.validate_phone(params.phone) == draft.phone
            and params.car_make.strip().lower() == (draft.car_make or "").lower()
            and params.car_model.strip().lower() == (draft.car_model or "").lower()
            and booking.normalize_services(params.services)[0] == draft.services
            and params.slot_id.strip().upper() == draft.slot_id
        )
    except ValueError:
        return False   # an argument that doesn't even validate can't match


def guard_create_booking(session: Session, params, user_message: str) -> str | None:
    """Server-side confirmation rules. Returns a refusal reason, or None if allowed.

    This is the real security boundary: whatever the model was told or tricked
    into doing, a booking only happens when all of these are true.
    """
    draft = session.draft
    # 1. We must actually be waiting for a confirmation.
    if session.state != BookingState.AWAITING_CONFIRMATION:
        return f"Not allowed: booking state is {session.state.value}, not AWAITING_CONFIRMATION."
    # 2. Every required detail is present.
    if not draft.is_complete():
        return f"Not allowed: missing details {draft.missing_fields()}."
    # 3. Nothing changed since the customer saw the summary.
    if session.summary_fingerprint != draft.fingerprint():
        return "Not allowed: details changed since the summary was shown."
    # 4. The summary was shown in the PREVIOUS turn, so this message is a reply
    #    to it (and not, e.g., a "yes" to some other question later on).
    if session.summary_turn != session.turn - 1:
        return "Not allowed: the customer's latest message was not a reply to the booking summary."
    # 5. The customer's own words are a clear "yes" (checked in Python, not by the model).
    if not is_clear_confirmation(user_message):
        return "Not allowed: the customer's latest message is not a clear 'yes'."
    # 6. The model is booking exactly what the customer saw.
    if not arguments_match_draft(params, draft):
        return "Not allowed: create_booking arguments differ from the summary the customer saw."
    return None
