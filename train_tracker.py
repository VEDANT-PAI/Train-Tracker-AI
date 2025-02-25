from tkinter import *
from tkinter import ttk, messagebox, scrolledtext
import requests, json
from PIL import ImageTk, Image
import http.client

root = Tk()
root.geometry('1366x768')
root.title("Live Train Status")
root.config(bg='#FBFEF9')  # Off-white background

# Custom colors using specified palette
PRIMARY_COLOR = '#0C6291'    # Dark blue
SECONDARY_COLOR = '#A63446'  # Dark red
ACCENT_COLOR = '#7E1946'     # Darker red
TEXT_COLOR = '#000004'       # Near-black
BACKGROUND_COLOR = '#FBFEF9' # Off-white

# Style configuration
style = ttk.Style()
style.configure('TButton', font=('Helvetica', 12, 'bold'), 
               padding=10, foreground=PRIMARY_COLOR, 
               background=PRIMARY_COLOR)
style.map('TButton', 
         background=[('active', PRIMARY_COLOR), ('disabled', '##0C6291')],
         foreground=[('active', '#0C6291')])

# Main container frame
main_frame = Frame(root, bg=PRIMARY_COLOR)
main_frame.pack(padx=20, pady=20, fill=BOTH, expand=True)

# Header Section
header_frame = Frame(main_frame, bg=PRIMARY_COLOR)
header_frame.pack(fill=X, pady=(0, 20))

Label(header_frame, 
      text="Live Train Tracker", 
      font=("Helvetica", 28, 'bold'), 
      fg='white', 
      bg=PRIMARY_COLOR).pack(pady=15)

# Content Section
content_frame = Frame(main_frame, bg=BACKGROUND_COLOR)
content_frame.pack(fill=BOTH, expand=True)

# Left Panel (Input)
input_frame = Frame(content_frame, bg=BACKGROUND_COLOR)
input_frame.pack(side=LEFT, padx=20, pady=10, fill=BOTH)

# Input Fields with Enhanced Placeholder Functionality
def create_input_field(parent, label_text, placeholder):
    frame = Frame(parent, bg=BACKGROUND_COLOR)
    frame.pack(pady=10, fill=X)
    
    label = Label(frame, text=label_text, font=('Helvetica', 14), 
                 bg=BACKGROUND_COLOR, fg=TEXT_COLOR)
    label.pack(anchor=W)
    
    entry = ttk.Entry(frame, font=('Helvetica', 14), width=25)
    entry.pack(pady=5, ipady=8, fill=X)
    
    # Placeholder functionality
    entry.insert(0, placeholder)
    entry.config(foreground='#666666')
    
    def on_entry_click(event):
        if entry.get() == placeholder:
            entry.delete(0, END)
            entry.config(foreground=TEXT_COLOR)
    
    def on_focusout(event):
        if entry.get() == '':
            entry.insert(0, placeholder)
            entry.config(foreground='#666666')
    
    entry.bind('<FocusIn>', on_entry_click)
    entry.bind('<FocusOut>', on_focusout)
    
    return entry

train_entry = create_input_field(input_frame, "Train Number:", "Example: 12056")
date_entry = create_input_field(input_frame, "Date (DD-MM-YYYY):", "Example: 25-02-2025")

# Right Panel (Image)
image_frame = Frame(content_frame, bg=BACKGROUND_COLOR)
image_frame.pack(side=RIGHT, padx=20, pady=10)

try:
    original_image = Image.open('rail-701x394.jpg')
    resized_image = original_image.resize((500, 300), Image.LANCZOS)
    img = ImageTk.PhotoImage(resized_image)
    image_label = Label(image_frame, image=img, bg=BACKGROUND_COLOR)
    image_label.image = img
    image_label.pack(pady=10)
except Exception as e:
    print(f"Image error: {str(e)}")

# Results Section
result_frame = Frame(main_frame, bg=BACKGROUND_COLOR)
result_frame.pack(fill=BOTH, expand=True, pady=20)

result_text = scrolledtext.ScrolledText(result_frame, wrap=WORD, 
                                       font=('Helvetica', 12), 
                                       bg='white', padx=10, pady=10,
                                       fg=TEXT_COLOR,
                                       insertbackground=PRIMARY_COLOR)
result_text.pack(fill=BOTH, expand=True)
result_text.insert(INSERT, "Train schedule will appear here...")
result_text.config(state=DISABLED)

# Configure scrollbar style
style.configure("Vertical.TScrollbar", background=BACKGROUND_COLOR,
                troughcolor=BACKGROUND_COLOR, bordercolor=BACKGROUND_COLOR,
                arrowcolor=PRIMARY_COLOR)

# Function to get train schedule from IRCTC API
def get_train_schedule(train_number):
    try:
        conn = http.client.HTTPSConnection("irctc1.p.rapidapi.com")
        headers = {
            'x-rapidapi-key': "f4c2b944b2msha5ab8d9b680cf63p11232fjsn90e737454cda",
            'x-rapidapi-host': "irctc1.p.rapidapi.com"
        }
        conn.request("GET", f"/api/v1/getTrainScheduleV2?trainNo={train_number}", headers=headers)
        res = conn.getresponse()
        data = res.read()
        return json.loads(data.decode("utf-8"))
    except Exception as e:
        messagebox.showerror("Error", f"Failed to fetch data: {str(e)}")
        return None

# Function to show train schedule
def show_train_schedule():
    train_number = train_entry.get()
    date = date_entry.get()
    
    # Input validation
    if not train_number.isdigit():
        messagebox.showerror("Error", "Please enter a valid train number",
                           icon='warning', parent=root)
        return
    
    result_text.config(state=NORMAL)
    result_text.delete(1.0, END)
    
    schedule_data = get_train_schedule(train_number)
    
    if schedule_data:
        try:
            formatted_data = json.dumps(schedule_data, indent=2)
            result_text.insert(INSERT, formatted_data)
        except:
            result_text.insert(INSERT, "Error formatting response data")
    
    result_text.config(state=DISABLED)

# Button Section
button_frame = Frame(main_frame, bg=PRIMARY_COLOR)
button_frame.pack(pady=20)

search_btn = ttk.Button(button_frame, text="Show Train Schedule", 
                       command=show_train_schedule, style='TButton')
search_btn.pack(pady=10, ipadx=20)

# Footer Section
footer_frame = Frame(root, bg=PRIMARY_COLOR)
footer_frame.pack(side=BOTTOM, fill=X)

root.mainloop()