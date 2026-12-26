# Side reading: found pages read alone

In a very long conversation a model finds a single fact and loses a chain of them (a name in one place, the name's town in
another, the town's number in a third): at the second step it names a wrong town with full confidence. The passages that
[recall](recall.md) finds hold the whole chain, and written in front of the question inside the long conversation they
change nothing. Read alone, with no conversation before them, they are used as any short text is. So they are read alone.

## What happens to a message

1. Recall finds passages behind the newest text for the user's message, as before.
2. The engine goes to the place before the message (position `N`, where it keeps a checkpoint anyway) and reads a short
   prompt there **as if the conversation began at `N`**: no older row is attended, the recurrent state starts empty.
   The prompt holds the passages and the message and asks for the facts the passages give, or the one word `NONE`.
3. The model writes them down. Its thoughts are dropped, the rows behind `N` are dropped, the state of `N` comes back from
   its checkpoint. The long conversation is where it was; nothing of it was read again.
4. The facts go in front of the user's message as a note, and the message is answered in the long conversation.

No second session, no second cache: the side reading uses the room the message itself is about to take.

## The front

`Front::run_chat` runs the side reading in the lane it holds for the request, before the request's own run.

- It runs when recall found pages of the conversation for the last user message, that message has no note yet, the engine
  says it can (`fresh=1` in its INFO line), the server has one lane, and the request is a plain one: no picture in it, no
  JSON format, no forced call, room in the context for both.
- The side prompt is the request's own prompt up to the header of the last user turn (`N` tokens) followed by a prompt of
  its own, rendered by the family's encoder as a conversation of one user message at low effort. It is sent as ids with
  `fresh=N`.
- Greedy, at most `kSideTokens` tokens. A client that leaves, or a server that ends, stops it like any run. An error, an
  empty answer, `NONE` or an answer cut inside the thoughts means no note; the request goes on as it would without.
- The note is a function of the conversation's texts and is kept with the message in the recall index, so every later
  request writes the same prompt and the K/V held for it goes on. A message for which nothing was found is remembered too:
  one side reading a message, however many tool calls follow.
- Where the model sees its whole past (no `kv-window`, or Mistral 5's, which hides nothing) the note stands alone; where
  old text is hidden from it, the pages stay in front of the message and the note follows them.
- The usage counts the note as part of the prompt. The side reading's own tokens and time are in the server's log.

## The engine

`GEN ... fresh=N ids`: the first `N` ids are the conversation, the rest is read as a conversation of its own.

- The read of the first `N` ids is any read: it goes on from the live conversation or a checkpoint, never beyond `N`.
- It stops at `N` exactly and a checkpoint is taken there and marked as the conversation's anchor. Without that checkpoint
  the request is refused: there would be no way back.
- `ModelSession::fresh_from(N)`: until it is told otherwise, rows from `N` on see nothing before `N`, and the running state
  is that of a new conversation. Positions, backing and context checks stay those of the whole conversation.
- No checkpoint is taken behind `N`, nothing is parked, stored or handed to a batch slot, no drafter runs, and the
  penalties count from `N`.
- However the request ends (done, stopped, cancelled, failed), the checkpoint at `N` is mounted, `fresh_from(-1)` switches
  the view back, and the live conversation is the first `N` ids.

A session whose model cannot do it says so (`NotImplemented`); the engine then leaves `fresh=1` out of its INFO line.

## The models

Where a position's cells lie side by side, the view of a conversation that begins at `N` is the same cache with its base
moved by `N` rows and positions counted from there. The kernels need nothing new.

- **Mistral 5**: attention and indexer carry no position, so the moved view is exact: a side reading gives the bits of the
  same prompt read in a new conversation (same chunks, same experts on the card).

## Tests

- `front_server_test`: the side request's ids and `fresh`, the note's place, one side reading a message through a tool loop,
  the cases that must not run one, a client that leaves meanwhile, `NONE`.
- The serve layer's tests: the way back to `N` after every kind of end, and that nothing behind `N` is ever reused.
- `mistral5_session_test`: a prompt read fresh at `N` against the same prompt in a new session, and the conversation's next
  tokens with and without a side reading in between.
