"""Find out whether the H1-2's hand cameras are plugged into this computer."""

import ctypes
import subprocess
import sys

# The D405s' serial numbers, as cl_realsense's h12_hand_cameras.launch.py asks for them.
HAND_CAMERA_SERIALS = frozenset({'323622271892', '126122270157'})
# librealsense's C API (rs_types.h): rs2_camera_info's serial number
_SERIAL_NUMBER = 1


def plugged_in(timeout=15.0):
    """
    Return the serial numbers of the RealSense cameras on this computer's USB ports.

    Runs _serial_numbers in a process of its own, for at most `timeout` s, so that neither a
    crash nor a hang of the library can stop the launch. Raise RuntimeError without an answer,
    or when it found none but could not read a camera.
    """
    try:
        done = subprocess.run([sys.executable, '-m', 'golem_bringup.hand_cameras'],
                              capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(str(error)) from error
    found = {line.split()[1] for line in done.stdout.splitlines() if line.startswith('serial ')}
    if done.returncode or (done.stderr.strip() and not found):
        raise RuntimeError((done.stderr.strip().splitlines()
                            or [f'librealsense ended with {done.returncode}'])[-1])
    return found


def _serial_numbers():
    """
    Return the serial numbers librealsense gives, without the cameras it cannot read.

    Asks librealsense, which the camera driver brings along: the number Linux shows for the
    USB device can be another one, the chip's. Raise OSError without the library, RuntimeError
    when it fails.
    """
    lib = ctypes.CDLL('librealsense2.so')
    pointer = ctypes.c_void_p

    def call(name, result, *args):
        """Call a librealsense function whose last argument takes its error."""
        error = ctypes.c_void_p()
        function = getattr(lib, name)
        function.restype = result
        value = function(*args, ctypes.byref(error))
        if error:
            text = lib.rs2_get_error_message
            text.restype = ctypes.c_char_p
            raise RuntimeError(f'{name}: {text(error).decode(errors="replace")}')
        return value

    def free(name, handle):
        """Release a librealsense object."""
        getattr(lib, name)(pointer(handle))

    context = call('rs2_create_context', pointer, call('rs2_get_api_version', ctypes.c_int))
    try:
        devices = call('rs2_query_devices', pointer, pointer(context))
        try:
            found = set()
            for i in range(call('rs2_get_device_count', ctypes.c_int, pointer(devices))):
                try:
                    device = call('rs2_create_device', pointer, pointer(devices), i)
                    try:
                        found.add(call('rs2_get_device_info', ctypes.c_char_p, pointer(device),
                                       _SERIAL_NUMBER).decode())
                    finally:
                        free('rs2_delete_device', device)
                except RuntimeError as failure:
                    print(failure, file=sys.stderr)
            return found
        finally:
            free('rs2_delete_device_list', devices)
    finally:
        free('rs2_delete_context', context)


def start_here(choice, find=plugged_in):
    """
    Return (whether to start the hand cameras' drivers on this computer, why).

    `choice`: 'true' or 'false' decide; 'auto' starts them when `find()` returns one of the
    hands' serial numbers. Without an answer from librealsense none start. Raise ValueError for
    another choice.
    """
    choice = choice.lower()
    if choice in ('true', 'false'):
        return choice == 'true', f'use_hand_cameras:={choice}'
    if choice != 'auto':
        raise ValueError(f'use_hand_cameras must be auto, true or false, not {choice!r}')
    try:
        here = HAND_CAMERA_SERIALS & find()
    except RuntimeError as error:
        return False, f'cannot look for them here ({error}); use_hand_cameras:=true starts them'
    if not here:
        return False, 'none is plugged into this computer'
    return True, f'{len(here)} of {len(HAND_CAMERA_SERIALS)} plugged into this computer'


if __name__ == '__main__':
    for number in sorted(_serial_numbers()):
        print('serial', number)
