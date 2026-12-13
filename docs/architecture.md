# Architecture

```
 caller speech (browser: hold the button or Space; the caller can talk over Jarvis at any time)
      |
      v
 speech-to-text      Sarvam saaras:v4, Roman-script output; ElevenLabs Scribe v3 as the fallback
      |
      v
 one turn            judge  (gpt-4.1-mini, runs alongside): "agreed to be put through", "reason known"
                     language: picked by code from the caller's words, so the voice never waits for the judge
                     agent  (gpt-5.4-mini, reasoning "none", streamed): 5 tools, picks what to do and say
      |
      v
 guards, in code     tool locks | leak guard | claim, promise, language and gender guards   every sentence, before it is spoken
      |
      v
 voice               ElevenLabs (Indian-accented voice "Sia"), sentence by sentence; fixed lines and fillers from a cache
      |
 call ends    ---->  one note per call -> outbox (SQLite) -> background POST -> Tailscale -> n8n -> sheet -> WhatsApp
```

Every turn, tool call, guard decision, notification and timing is logged to SQLite and can be replayed
(`python show.py <call id>`).

## A full example call

A caller reaches Jarvis in the browser (hold the button or Space to talk). Each line below is marked with who
wrote it: **code** (a fixed line, same every call) or **model** (the wording varies).

```
Jarvis (code):   "Hello, Jarvis this side, Jatin ki AI assistant. Woh abhi phone nahi utha sakte.
                  Aap apna naam aur kis baare mein baat karni thi, bata sakte hain?"
Caller:          "Hi, this is Rahul. It's about the VPS renewal."
Jarvis (model):  "Thanks, Rahul. Should I try calling him, or take a message?"
                                           (name + reason known: the offer itself counts as the request)
Caller:          "Yes, try him."
  -> try_reach_owner         locks checked in code, then my phone rings: "Incoming call from Rahul: VPS renewal"
Jarvis (code):   "One sec, trying him now."                       (hold line while it rings)
                 ... I decline ...
Jarvis (code):   "Jatin couldn't take the call right now. Should I take a message for him?"
Caller:          "Yes, ask him to call me back, it's urgent."
  -> take_message            name checked, saved
Jarvis (code):   "Okay, I will pass it on to him. Anything else you want me to tell him?"
Caller:          "No, bye."
  -> end_call                outcome: message
Jarvis (code):   "Okay, thank you for calling. Take care, bye."
  -> call ends               one WhatsApp:
                             "📝 Rahul left a message: Rahul called; please call him back about the VPS renewal. (urgent)"
```

## Authority in code, judgment in the prompt

The model decides *what to do* and *how to say it*. Anything that must never go wrong is decided in Python,
where the model can't talk its way past it:

- **Ringing me:** the ring tool isn't on the model's menu until the caller has asked for me or Jarvis has
  offered to try me. It is refused unless the caller agreed to that offer or explicitly asked to be put through
  (read by the judge), a name and a reason are known (or the caller said there's no particular reason), and I
  haven't been rung yet on this call. The call connects only on my explicit "yes".
- **Saving:** junk names and reasons are rejected; a note that repeats one already saved is refused.
- **Call flow:** each tool at most once per turn; `end_call` can't ride along with the first save or with a ring.
- **Lines spoken by code, not the model:** the openers, the hold line, the "anything else?" follow-up, the
  decline and refusal lines, "connecting you now", short confirmations, every goodbye, the outage lines and
  the fillers. Most of these were once model lines that went wrong in a test; a fixed line can't.
- **Barge-in:** if the caller talks over Jarvis, audio stops, the rest of the reply is cancelled, and the
  history keeps only what the caller actually heard. A tool either completed before the interruption (kept,
  logged) or never started. Presses under 0.3 s are ignored, so an accidental tap doesn't cut Jarvis off.

The prompt handles tone, language (Roman Hinglish or English, following the caller), urgency, and which tool
fits what the caller said. The sentence-level honesty guards are described in [evals.md](evals.md).

## Family calls

Family members are recognised by caller ID and are never screened: my phone rings before Jarvis says a word.

- **I decline** (the Decline button): Jarvis opens with "Hello, Jarvis this side, Jatin ki AI assistant. Jatin
  abhi call nahi le paaye. Koi message dena hai unke liye?". There is no second
  ring after a decline, ever.
- **I don't pick up** (no answer within the ring time): "...Jatin ne abhi phone nahi uthaya. Ek baar aur try
  karoon, ya koi message de doon?". If they want another try, it rings **once** more.
- Any further ring request is refused with a fixed line. The locks are in code: at most 2 rings per family
  call, none after a decline, and connecting still needs my yes.
- Family messages need no name or reason, and stay in the caller's own words in Roman script ("ghar
  jaldi aa jao"). A private mapping in `.env` (`FAMILY_NAMES=1111:Papa,...`) names them in notes, on my phone
  and on the page; it never enters the repo, and unmapped numbers read "Family member".

How the family flow is tested: [evals.md](evals.md#family-scenarios).

## WhatsApp notes

One WhatsApp per call, sent when the call ends, never during it:

- one message: that message, as saved: "📝 Rahul left a message: Rahul called; please call him back. (urgent)"
- several: one line: "📝 Rahul left 2 messages: 1) … 2) …"
- none: a summary: "📞 Rohit called about the VPS renewal. No message left.", "📞 Sales call from Amit (SEO
  services). No message left.", "📞 Priya called about the invoice; you took the call.", "🏠 Family call – Papa
  called about dinner tonight. No message left."

```
 call ends -> one note built by code -> outbox row in jarvis.db (local write) -> the server goes on
              background worker -> Tailscale (encrypted) -> n8n webhook -> sheet -> WhatsApp
```

- **Code builds every line.** For calls with no message, the model supplies only a short topic ("the VPS
  renewal"). Code throws it out if it's in Hindi script or too long, and sends "Rohit called. No message left."
  instead. Evals and tests never make that request.
- **One JSON shape**, with one `note_id` per call (`jarvis-<call>-<start time>-call-1`), so a retry is
  recognisable and n8n can answer "duplicate" instead of sending it twice. `type` is always "message", the only
  type my n8n workflow accepts (it answers 400 to anything else).
- **Every call ends, so every WhatsApp goes out:** the page hangs up when its tab closes, and the server ends a
  call after 5 minutes with no activity (`JARVIS_IDLE_END_S`).
- **Failures are kept, not lost:** anything but `200 {"saved": true}` (or `"duplicate": true`) stays in the
  outbox and is retried with backoff (10 s up to hourly, about two days), also after a server restart. Each
  attempt is logged (`notify_sent`, or `notify_failed` with 401 / 400 / 5xx / timeout / unreachable).
- **Off unless configured;** the shared secret travels only in a header and is never logged. Tests run against
  a stub webhook: success, a 500 then a retry with the same id, a duplicate reply, a 3 s webhook (the save
  took 9 ms), no URL set, the family name mapping, nothing sent until the call ends, one post per call,
  combined and summary lines, and a failed topic falling back to code.

## Known issues and next steps

- **No reminders (removed 2026-12-01).** Jarvis only takes a message or tries ringing me. A callback
  request is a message ("please call him back"); urgent ones are marked "(urgent)" on WhatsApp. Nothing is
  scheduled: there is no timed alert.
- **Watch items, counted in every eval run:** offers made in the same line as asking the reason (allowed:
  nothing rings without a reason); a lead-in in the middle of a family note
  ("Home is fine; caller asked you to call them").
- **The grader is noisy on refusals:** "I can't chat about the match" is flagged now and then (1 in 4
  re-scores of the same reply), although refusals are listed as not claims. Failures are read in the replay
  before any fix.
- **Third-person notes** still appear in 3-4 calls per full run ("Neha called; she asked me to tell you...").
- **Summary topics come from the model:** a sales caller's company name is dropped ("Sales call from an unnamed
  caller (solar panels)"), and a scam is labelled a sales call.
- **Latency:** the next step is transcribing while the caller is still talking (deferred).
- **Demo scope:** browser push-to-talk, one call at a time, no telephony yet.
