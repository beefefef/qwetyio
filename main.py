import os
# Устанавливаем переменную, чтобы Kivy не перехватывал аргументы командной строки
os.environ['KIVY_NO_ARGS'] = '1'

from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.scrollview import ScrollView
from kivy.uix.label import Label
from kivy.core.window import Window
from kivy.clock import Clock
from threading import Thread

# --- Блок для нейросети ---
# Обернем в try-except, чтобы приложение не падало при запуске на ПК без GPU
try:
    import torch
    # Используем правильный класс для Seq2Seq моделей, как T5
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    NEURAL_NETWORK_ENABLED = True
except ImportError:
    print("WARNING: torch or transformers not found. Running in echo mode.")
    NEURAL_NETWORK_ENABLED = False
# ---------------------------

# Задаем приятный цвет фона
Window.clearcolor = (0.95, 0.95, 0.95, 1)

class ChatBotApp(App):
    def build(self):
        # --- Переменные для модели ---
        self.tokenizer = None
        self.model = None
        self.is_generating = False # Флаг, чтобы не отправлять новые запросы, пока генерируется старый

        # --- Главный контейнер всего приложения ---
        self.main_layout = BoxLayout(orientation='vertical', padding=10, spacing=10)

        # --- Область для истории сообщений ---
        self.history_view = ScrollView()
        self.chat_history = BoxLayout(orientation='vertical', spacing=15, size_hint_y=None)
        self.chat_history.bind(minimum_height=self.chat_history.setter('height'))
        self.history_view.add_widget(self.chat_history)
        
        # --- Нижняя часть с полем ввода и кнопкой ---
        bottom_layout = BoxLayout(orientation='horizontal', size_hint_y=None, height=50, spacing=10)

        # --- Поле для ввода текста ---
        self.text_input = TextInput(
            hint_text='Спроси что-нибудь...', 
            multiline=False,
            font_size=18,
            size_hint_x=0.75,
            background_color=(1, 1, 1, 1),
            foreground_color=(0, 0, 0, 1)
        )
        self.text_input.bind(on_text_validate=self.send_message)

        # --- Кнопка "Отправить" ---
        self.send_button = Button(
            text='Отправить', 
            size_hint_x=0.25,
            background_color=(0.2, 0.6, 0.86, 1),
            color=(1, 1, 1, 1),
            font_size=18
        )
        self.send_button.bind(on_press=self.send_message)

        bottom_layout.add_widget(self.text_input)
        bottom_layout.add_widget(self.send_button)

        # --- Собираем все вместе ---
        self.main_layout.add_widget(self.history_view)
        self.main_layout.add_widget(bottom_layout)

        # Запускаем загрузку модели в отдельном потоке, чтобы не блокировать UI
        if NEURAL_NETWORK_ENABLED:
            self.add_message("Бот: Загружаю модель, пожалуйста, подождите...", 'bot')
            Thread(target=self.load_model).start()

        return self.main_layout

    def load_model(self):
        """
        Загружает токенизатор и модель из локальной папки.
        Выполняется в отдельном потоке.
        """
        try:
            # ИЗМЕНЕНИЕ: Получаем абсолютный путь к папке с моделью
            # Это гарантирует, что приложение найдет папку, где бы оно ни было запущено
            app_root = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(app_root, "dialofred_model")
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
            # Вызываем обновление UI в основном потоке Kivy
            Clock.schedule_once(lambda dt: self.add_message("Бот: Модель загружена! Можешь задавать вопросы.", 'bot'))
        except Exception as e:
            error_message = f"Бот: Ошибка при загрузке модели: {e}"
            Clock.schedule_once(lambda dt: self.add_message(error_message, 'bot'))

    def send_message(self, instance):
        if self.is_generating:
            # Если модель уже генерирует ответ, ничего не делаем
            return

        user_question = self.text_input.text.strip()
        if not user_question:
            return
            
        self.add_message(f"Ты: {user_question}", 'user')
        self.text_input.text = ''

        if not NEURAL_NETWORK_ENABLED:
            self.add_message("Бот: Библиотеки для нейросети не найдены.", 'bot')
            return

        if self.model is None:
            self.add_message("Бот: Модель еще не загружена.", 'bot')
            return

        # Устанавливаем флаг, что генерация началась
        self.is_generating = True
        self.add_message("Бот: Думаю...", 'bot_thinking')
        
        # Запускаем генерацию ответа в отдельном потоке
        Thread(target=self.get_bot_response, args=(user_question,)).start()

    def get_bot_response(self, question):
        try:
            input_text = f"<SC1>- {question}\n- <extra_id_0>"
            inputs = self.tokenizer(input_text, return_tensors='pt').to(self.model.device)
            generated_token_ids = self.model.generate(
                **inputs,
                max_length=200,
                eos_token_id=self.tokenizer.eos_token_id,
                early_stopping=True,
                do_sample=True,
                temperature=0.7,
                top_k=0,
                top_p=0.8,
                num_return_sequences=1,
                no_repeat_ngram_size=2,
                repetition_penalty=1.2,
                length_penalty=1.0
            )
            response = self.tokenizer.decode(generated_token_ids[0], skip_special_tokens=True).strip()
            Clock.schedule_once(lambda dt: self.update_chat_with_response(response))
        except Exception as e:
            error_message = f"Ошибка генерации: {e}"
            Clock.schedule_once(lambda dt: self.update_chat_with_response(error_message))

    def update_chat_with_response(self, response):
        if self.chat_history.children:
            last_widget = self.chat_history.children[0]
            if "Думаю..." in last_widget.text:
                self.chat_history.remove_widget(last_widget)

        self.add_message(f"Бот: {response}", 'bot')
        self.is_generating = False

    def add_message(self, text, sender):
        message = Label(
            text=text,
            font_size=16,
            halign='left',
            valign='top',
            size_hint_y=None,
            text_size=(self.chat_history.width * 0.9, None),
            padding=(10, 10)
        )
        message.bind(texture_size=message.setter('size'))

        if sender == 'user':
            message.color = (0.2, 0.2, 0.2, 1)
        elif sender == 'bot_thinking':
            message.color = (0.5, 0.5, 0.5, 1)
        else:
            message.color = (0, 0.4, 0.7, 1)

        self.chat_history.add_widget(message, index=0)

if __name__ == '__main__':
    ChatBotApp().run()