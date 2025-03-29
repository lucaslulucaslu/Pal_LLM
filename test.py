import os
import pygetwindow as gw
import pyautogui
import base64
import io
from pal_llm.llm_wrapper import openai_completion
from pal_llm.schemas import ActionTypes
from pal_llm.execute import execute_command, focus_window
import time

# Add game state memory
previous_states = []
MAX_MEMORY_STATES = 5  # Increased for better context


def process_game_frame():
    global previous_states

    all_windows = gw.getAllWindows()
    pal_winow = [win for win in all_windows if win.title.startswith("Pal Win95")][0]

    x, y = pal_winow.left, pal_winow.top
    width, height = pal_winow.width, pal_winow.height
    
    # Capture screenshot dynamically
    screenshot = pyautogui.screenshot(region=(x, y, width, height))
    buffer = io.BytesIO()
    screenshot.save(buffer, format="PNG")
    image_png = buffer.getvalue()
    base64_image = base64.b64encode(image_png).decode("utf-8")

    # Store game state to provide context
    if len(previous_states) >= MAX_MEMORY_STATES:
        previous_states.pop(0)  # Remove oldest state
    previous_states.append({
        "image": base64_image, 
        "timestamp": time.time(),
        "screen_position": (x, y, width, height)
    })

    # Build context with previous actions and more detailed history
    context = ""
    if len(previous_states) > 1:
        context = "Previous action taken history:\n"
        for i, state in enumerate(previous_states[:-1]):
            action = state.get('action_taken', 'No action recorded')
            timestamp = time.strftime("%H:%M:%S", time.localtime(state.get('timestamp')))
            context += f"- Actions: {i+1} [time:{timestamp}], {action}\n"
            
            # If there was movement, add the result
            if 'action_reason' in state:
                context += f"  Action reason: {state['action_reason']}\n"

    # Enhanced system prompt with directional guidance and multi-step instructions
    system_prompt = """You are a helpful AI assistant that helps users play a RPG game.
    
        IMPORTANT DIRECTION REFERENCE:
        - The map is rotated 45 degrees from standard orientation
        - UP key = Move character ↗️ (northeast on screen)
        - RIGHT key = Move character ↘️ (southeast on screen)  
        - DOWN key = Move character ↙️ (southwest on screen)
        - LEFT key = Move character ↖️ (northwest on screen)

        In isometric RPGs like this, the character moves diagonally relative to the screen:
        - Moving UP doesn't move the character to the top of the screen, but to the top-right
        - Moving RIGHT doesn't move the character to the right, but to the bottom-right
        - Moving DOWN doesn't move the character to the bottom, but to the bottom-left
        - Moving LEFT doesn't move the character to the left, but to the top-left
        
        IMPORTANT: When exploring, create a multi-step plan by returning MULTIPLE actions in the action_response list - 
        not just one action. For example, to move northeast for three steps, include three separate UP actions in your 
        action_response list.
        """

    # Enhanced user prompt with explicit direction instructions and multi-step planning
    user_prompt = f"""
    {context}
    
    Your task is to analyze the current game state and provide the next actions to take as well as extract the conversation from current game state.

    1. Analyze the current game state and provide the next actions to take.
        - up, down, left, right are actions to move the character in the game.
        - space is the action to interact with objects in the game.
        - esc is the action to open the status menu in the game.
        
        - If the game state is during a conversation, provide the next action to be space.
        
        - If the game state is during map exploration:
          * IMPORTANT: Return MULTIPLE movement actions - between 3-5 steps - in your action_response list
          * For example, include multiple "up" actions to move northeast toward a destination
          * If you feel stuck, provide a different direction to try
          
          CRITICAL MOVEMENT GUIDE:
          * UP key = Character moves top right↗️ (northeast)
          * RIGHT key = Character moves bottom right↘️ (southeast) 
          * DOWN key = Character moves bottom left↙️ (southwest)
          * LEFT key = Character moves top left↖️ (northwest)
        
        - If the game state is during a battle, provide multiple actions to navigate menus and select actions.
        - If the game state is during an animation, provide the next action to be wait.
    
    2. Output the action response with the next actions to take.    
    
    3. Extract the conversation from the current game state.
    
    4. When navigating, clearly state which direction you want the character to move ON THE SCREEN, not just the key. For example: "Actions to move northeast toward the building: UP, UP, UP"
    """

    # Check if we've been moving around but getting nowhere
    movement_stuck = False
    if len(previous_states) >= 3:
        # Check if we've been giving movement commands but position doesn't change
        movement_commands = 0
        for state in previous_states[-3:]:
            if state.get('action_taken') and any(dir in state.get('action_taken', '') for dir in ['up', 'down', 'left', 'right']):
                movement_commands += 1
        
        if movement_commands >= 2:
            # Add special instruction if we seem to be having direction issues
            user_prompt += """
            
            NOTE: We may be having trouble with directions. Remember:
            - The character moves DIAGONALLY on the screen, not orthogonally
            - Carefully observe the screen borders/landmarks to confirm direction
            - If we seem stuck, try a different direction
            """
            movement_stuck = True

    model_name = "gemini-2.0-flash"
    response = openai_completion(system_prompt, model_name, base64_image, user_prompt)

    # Record the action taken for future context
    if hasattr(response, "action_response") and response.action_response:
        actions = [a.action_type.value for a in response.action_response]
        previous_states[-1]["action_taken"] = str(actions)
        previous_states[-1]["action_reason"] = response.action_reason

    print(response)
    focus_window(pal_winow.title)
    for action in response.action_response:
        execute_command(action.action_type.value)
        # Add small delay between commands for better control
        # time.sleep(0.3)

    return response

# Main loop to continuously process frames
while True:
    try:
        response = process_game_frame()
        time.sleep(1)  # Slightly longer delay for better observation between actions
    except Exception as e:
        print(f"Error in processing frame: {e}")
        time.sleep(5)  # Longer delay on error
#test