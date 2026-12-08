"""Snapshot-based undo/redo of the project state."""
import copy


class UndoStack:
    def __init__(self, limit=200):
        self.undo = []
        self.redo = []
        self.limit = limit

    def push(self, state):
        self.undo.append(copy.deepcopy(state))
        if len(self.undo) > self.limit:
            self.undo.pop(0)
        self.redo.clear()

    def pop_undo(self, current):
        if not self.undo:
            return None
        self.redo.append(copy.deepcopy(current))
        return self.undo.pop()

    def pop_redo(self, current):
        if not self.redo:
            return None
        self.undo.append(copy.deepcopy(current))
        return self.redo.pop()

    def clear(self):
        self.undo.clear()
        self.redo.clear()
