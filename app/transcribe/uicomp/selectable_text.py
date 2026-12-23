"""
This module defines a custom Tkinter component, SelectableText, which extends the functionality
of a Tkinter Frame. The SelectableText component is designed to display multiple lines of text
with integrated scrolling and interactive features.

Classes:
    SelectableText: A custom Tkinter Frame component that allows for displaying, highlighting,
                    and interacting with lines of text within a Text widget. Supports adding
                    text to the top or bottom, clearing text, scrolling, deleting specific rows,
                    and more.

Example Usage:
    import customtkinter as ctk
    from selectable_text import SelectableText

    if __name__ == "__main__":
        ctk.set_appearance_mode("dark")
        app = SelectableText()

        # Add a lot of lines of text
        lines_of_text = [f"Line {i}: This is an example of a long line of text that should wrap around the Text widget."
                         for i in range(1, 101)]
        for line in lines_of_text:
            app.add_text_to_bottom(line)

        app.mainloop()

Methods:
    set_callbacks(self, onTextClick)
        Set callback handlers for click events.

    clear_all_text(self)
        Clear all text from the component.

    on_text_click(self, event)
        Handle the click event on the Text widget, highlighting the clicked line.

    on_double_click(self, event)
        Handle the double-click event on the Text widget.

    scroll_to_top(self)
        Scroll the Text widget to the top.

    scroll_to_bottom(self)
        Scroll the Text widget to the bottom.

    add_text_to_top(self, input_text: str)
        Add text to the top of the Text widget.

    add_text_to_bottom(self, input_text: str)
        Add text to the bottom of the Text widget.

    add_keyed_row(self, row_key: str, input_text: str)
        Add a row that can be replaced later.

    upsert_keyed_row(self, row_key: str, input_text: str)
        Replace the row with this key, or add it.

    delete_last_2_row(self)
        Delete the last 2 rows of text.

    get_text_last_3_rows(self) -> str
        Get the text of the last 3 rows.
"""

from tkinter import Text, Scrollbar, END, Menu, TclError
import customtkinter as ctk


class SelectableText(ctk.CTkFrame):
    """Custom TKinter Component to display multiple lines of text
    and support custom functionality on clicking a line of text.
    """

    context_menu = None

    def __init__(self, master=None, **kwargs):
        super().__init__(master, **kwargs)

        self.text_widget = Text(self, wrap="word", undo=True, width=40,
                                background='#252422', font=("Arial", 20),
                                foreground='#639cdc')
        self.scrollbar = Scrollbar(self, command=self.text_widget.yview)
        self.text_widget.config(yscrollcommand=self.scrollbar.set)

        self.text_widget.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.text_widget.bind("<Button-1>", self.on_text_click)
        # Handler for left mouse click up
        # self.text_widget.bind("<ButtonRelease-1>", self.on_text_select)
        # Handler for double click
        # self.text_widget.bind("<Double-1>", self.on_double_click)

        # Define the tag for highlighting
        self.text_widget.tag_configure("highlight", background="white")
        self.on_text_click_cb = None

        # Bind right click menu
        self.text_widget.bind("<Button-3>", self.show_context_menu)

    def add_right_click_menu(self, label, command):
        """Add an entry to the right click menu.
        """
        if not self.context_menu:
            self.context_menu = Menu(self, tearoff=0)
        self.context_menu.add_command(label=label, command=command)

    def get_selected_text(self):
        self.text_widget.selection_get()

    def add_right_menu_separator(self):
        """Add a separator to right click menu.
        """
        self.context_menu.add_separator()

    def show_context_menu(self, event):
        """Show the context menu.
        """
        if self.context_menu:
            self.context_menu.post(event.x_root, event.y_root)

    def copy_text(self):
        try:
            self.clipboard_clear()
            self.clipboard_append(self.selection_get())
        except TclError:
            pass  # No text selected

    def set_callbacks(self, onTextClick):
        """Set callback handlers
        """
        self.on_text_click_cb = onTextClick

    def clear_all_text(self):
        """Clear all text from the component
        """
        self.text_widget.configure(state="normal")
        self.text_widget.delete("1.0", END)
        self.text_widget.configure(state="disabled")

    def on_text_click(self, event):
        """Handle the click event on the Text widget."""
        # Remove the previous highlight
        self.text_widget.tag_remove("highlight", "1.0", END)

        # Get the index of the clicked line
        index = self.text_widget.index(f"@{event.x},{event.y}")
        line_number = int(index.split(".", maxsplit=1)[0])

        # Get the text of the clicked line
        line_start = f"{line_number}.0"
        line_end = f"{line_number}.end"
        line_text = self.text_widget.get(line_start, line_end).strip()

        # Add the highlight tag to the clicked line
        self.text_widget.tag_add("highlight", line_start, line_end)
        self.on_text_click_cb(line_text)

    def on_double_click(self, event):
        """Handler for double click
        """
        index = self.text_widget.index(f"@{event.x},{event.y}")
        line_start = self.text_widget.index(f"{index} linestart")
        line_end = self.text_widget.index(f"{index} lineend")
        self.text_widget.tag_add('SEL', line_start, line_end)
        self.text_widget.mark_set("insert", line_end)
        self.text_widget.see("insert")
        self.text_widget.focus()

    def scroll_to_top(self):
        """
        Scroll the Text widget to the top.
        """
        self.text_widget.yview_moveto(0)

    def scroll_to_bottom(self):
        """
        Scroll the Text widget to the bottom.
        """
        self.text_widget.yview_moveto(1)

    def add_text_to_top(self, input_text: str):
        """
        Add text to the top of the Text widget.
        """
        self.text_widget.configure(state="normal")
        self.text_widget.insert("1.0", input_text + "\n")
        self.text_widget.configure(state="disabled")

    def add_text_to_bottom(self, input_text: str):
        """
        Add text to the bottom of the Text widget.
        """
        self.text_widget.configure(state="normal")
        self.text_widget.insert(END, input_text + "\n")
        self.text_widget.configure(state="disabled")

    @staticmethod
    def _row_tag(row_key: str) -> str:
        return f"transcript-row-{row_key}"

    def upsert_keyed_row(self, row_key: str, input_text: str):
        """Insert or replace a transcript row without depending on its position."""
        tag = self._row_tag(row_key)
        self.text_widget.configure(state="normal")
        ranges = self.text_widget.tag_ranges(tag)
        if ranges:
            start, end = ranges[0], ranges[1]
            self.text_widget.delete(start, end)
            self.text_widget.insert(start, input_text + "\n", tag)
        else:
            start = self.text_widget.index(END)
            self.text_widget.insert(END, input_text + "\n", tag)
        self.text_widget.configure(state="disabled")
        self.scroll_to_bottom()

    def has_keyed_row(self, row_key: str) -> bool:
        """Whether there is a row with this key."""
        return bool(self.text_widget.tag_ranges(self._row_tag(row_key)))

    def add_keyed_row(self, row_key: str, input_text: str):
        """Add a row at the bottom. The key now belongs to this row, an earlier row with it stays as it is."""
        self.text_widget.tag_delete(self._row_tag(row_key))
        self.upsert_keyed_row(row_key, input_text)

    def replace_line(self, line_start: str, input_text: str):
        """Replace the text of a line, which stays part of the same row."""
        tags = [tag for tag in self.text_widget.tag_names(line_start) if tag.startswith(self._row_tag(""))]
        self.text_widget.configure(state="normal")
        self.text_widget.delete(line_start, f"{line_start} lineend")
        self.text_widget.insert(line_start, input_text, tags)
        self.text_widget.configure(state="disabled")

    def finalize_keyed_row(self, row_key: str, input_text: str):
        """Replace a transient row with final text and remove its provider tag."""
        tag = self._row_tag(row_key)
        self.text_widget.configure(state="normal")
        ranges = self.text_widget.tag_ranges(tag)
        if ranges:
            start, end = ranges[0], ranges[1]
            self.text_widget.delete(start, end)
            self.text_widget.insert(start, input_text + "\n")
        else:
            self.text_widget.insert(END, input_text + "\n")
        self.text_widget.configure(state="disabled")
        self.scroll_to_bottom()

    def key_last_row(self, row_key: str, start_text: str):
        """Give a key to the last row that starts with the given text."""
        last_line_index = int(self.text_widget.index('end-1c').split('.', maxsplit=1)[0])
        for line_number in range(last_line_index, 0, -1):
            line_start = f"{line_number}.0"
            if self.text_widget.get(line_start, f"{line_number}.end").startswith(start_text):
                self.text_widget.tag_add(self._row_tag(row_key), line_start, f"{line_number + 1}.0")
                break

    def delete_last_2_row(self):
        """Delete last 2 rows of text
        """
        self.text_widget.configure(state="normal")
        last_index = self.text_widget.index("end-2c linestart")
        second_last_index = self.text_widget.index(f"{last_index} -1 lines")
        self.text_widget.delete(second_last_index, "end-1c")
        self.text_widget.configure(state="disabled")

    def get_text_last_3_rows(self) -> str:
        """Gets the text of last 3 rows
        """
        last_index = self.text_widget.index("end-1c linestart")
        second_last_index = self.text_widget.index(f"{last_index} -1 lines")
        third_last_index = self.text_widget.index(f"{second_last_index} -1 lines")
        line_text = self.text_widget.get(third_last_index, "end-1c")
        return line_text


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    app = SelectableText()

    # Add a lot of lines of text
    lines_of_text = [f"Line {i}: This is an example of a long line of text that should wrap around the Text widget." for i in range(1, 101)]
    for line in lines_of_text:
        app.add_text_to_bottom(line)

    app.mainloop()
